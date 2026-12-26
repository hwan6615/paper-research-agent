"""위키를 주제로 검색합니다. 방법 이름이 없는 질문('캡션을 활용하는 방법들은?')과 용어 질문('MdR이 무슨 뜻이야?')에 씁니다.

색인은 논문 페이지의 절(요약, 방법, 결과, 메모)과 용어 페이지입니다. 질문은 한국어이고 위키는 영어라 bge-m3 벡터가 주된 점수이고,
영문 용어는 BM25가 돕습니다(6단계의 Retriever를 그대로 씀). 질문에 제목이나 별칭이 그대로 나온 용어 페이지는 점수와 상관없이 넣습니다.
검색이라 빠짐없이 찾았다고 할 수 없으므로, 답에는 코드가 그 안내를 붙입니다.
"""
import re
from functools import lru_cache

from . import llm, names, tool_search
from .kbdefs import WIKI, page_body

HITS = 10            # 먼저 볼 조각의 수
MAX_PAPERS = 5       # 답에 줄 논문 수
MAX_TERMS = 2        # 답에 줄 용어 페이지 수
SECTION_CHARS = 2500  # 조각마다 답에 주는 글자 수
EMBED_CHARS = 2000   # 조각마다 임베딩하는 글자 수. 긴 결과 표가 뜻을 흐리지 않게 앞부분만 봅니다


def documents() -> list:
    """[{'page': 논문 id나 'term 이름', 'section', 'text', 'names'}]. names는 용어 페이지의 제목과 별칭."""
    out = []
    for path in sorted((WIKI / "papers").glob("*.md")):
        body = page_body(path.read_text(encoding="utf-8"))
        title = body.split("\n", 1)[0].lstrip("# ").strip()
        for part in re.split(r"\n(?=## )", body)[1:]:
            section, _, text = part[3:].partition("\n")
            out.append({"page": path.stem, "title": title, "section": section.strip(), "text": text.strip(), "names": ()})
    for path in sorted((WIKI / "entities").glob("*.md")):
        body = path.read_text(encoding="utf-8")
        title = body.split("\n", 1)[0].lstrip("# ").strip()
        alias = re.search(r"^Aliases: (.+)$", body, re.M)
        also = [a.strip() for a in alias[1].split(",") if a.strip() != "(none)"] if alias else []
        out.append({"page": f"term {title}", "title": title, "section": "term", "text": body.split("\n", 1)[1].strip(), "names": (title, *also)})
    return out


class TopicIndex:
    def __init__(self, embed=llm.embed, docs: list = None):
        self.docs, self.embed = docs if docs is not None else documents(), embed
        texts = [f"{d['title']}. {d['section']}\n{d['text']}"[:EMBED_CHARS] for d in self.docs]
        self.retriever = tool_search.Retriever(range(len(texts)), texts, embed(texts))

    def named(self, question: str) -> list:
        """제목이나 별칭이 질문에 낱말로 나온 용어 페이지. 길게 맞은 것부터."""
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9@\-+/.]*(?:\s+[A-Za-z0-9][A-Za-z0-9@\-+/.]*)*", question)
        spans = {names.key(w) for run in words for p in [run.split()] for i in range(len(p)) for j in range(i + 1, len(p) + 1)
                 for w in [" ".join(p[i:j])]} - {""}
        found = {n: max((len(names.key(a)) for a in d["names"] if len(names.key(a)) > 1 and names.key(a) in spans), default=0)
                 for n, d in enumerate(self.docs) if d["names"]}
        return sorted((n for n in found if found[n]), key=lambda n: -found[n])

    def search(self, question: str) -> list:
        """[(페이지, 글)]. 용어 페이지가 앞이고, 논문은 맞은 순서대로 요약과 맞은 절을 묶습니다."""
        hits = self.retriever.search(question, self.embed([question])[0], HITS)
        order = list(dict.fromkeys(self.named(question) + hits))
        terms = [n for n in order if self.docs[n]["section"] == "term"][:MAX_TERMS]
        out = [(self.docs[n]["page"], self.docs[n]["text"][:SECTION_CHARS]) for n in terms]
        for page in list(dict.fromkeys(self.docs[n]["page"] for n in order if self.docs[n]["section"] != "term"))[:MAX_PAPERS]:
            parts = [d for n, d in enumerate(self.docs) if d["page"] == page and (d["section"] == "Summary" or n in hits)]
            out.append((page, f"# {parts[0]['title']}\n\n" + "\n\n".join(f"## {d['section']}\n{d['text'][:SECTION_CHARS]}" for d in parts)))
        return out


@lru_cache(maxsize=1)
def index() -> TopicIndex:
    return TopicIndex()

"""방법 이름을 같은 대상으로 묶습니다. 모델 호출 없이 인용 번호와 참고문헌 제목을 근거로 씁니다.

규칙 (docs/PLAN.md의 이름 묶기 점검)
- 표나 본문에서 이름 바로 뒤의 인용 번호를 찾아 원본 HTML의 참고문헌 제목으로 바꿉니다.
- 참고문헌 제목이 코퍼스 논문의 제목과 같으면 그 논문의 제안 방법입니다.
- 한 논문 안에서 여러 이름이 같은 번호를 쓰면 수치를 가져온 출처일 수 있어 서로 다른 대상으로 둡니다.
- 확실하지 않으면 묶지 않습니다. 틀리게 묶는 것보다 따로 남는 쪽이 덜 해롭습니다.
"""
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path


def key(text: str) -> str:
    """VSE와 VSE++처럼 +로만 갈리는 이름이 있어 +는 남깁니다."""
    return re.sub(r"[^a-z0-9+]", "", text.lower())


def clean(title: str) -> str:
    """따옴표와 끝의 연도를 떼어 냅니다. “Title”, 2020 -> Title"""
    title = re.sub(r"[“”\"']", "", title).strip()
    return re.sub(r"[,.]?\s*\(?(19|20)\d{2}\)?\.?$", "", title).strip(" .,")


class _Bib(HTMLParser):
    """ltx_bibitem마다 번호와 칸(ltx_bibblock) 목록을 모읍니다."""

    def __init__(self):
        super().__init__()
        self.items, self.depth, self.cur, self.block, self.in_tag = [], 0, None, None, False

    def handle_starttag(self, tag, attrs):
        cls = (dict(attrs).get("class") or "").split()
        if self.cur is not None:
            self.depth += 1
            if "ltx_bibblock" in cls:
                self.block, self.block_depth = [], self.depth
            if "ltx_tag_bibitem" in cls:
                self.in_tag, self.tag_depth, self.tag_text = True, self.depth, ""
        elif tag == "li" and "ltx_bibitem" in cls:
            self.cur, self.depth = {"num": None, "blocks": []}, 0

    def handle_endtag(self, tag):
        if self.cur is None:
            return
        if self.in_tag and self.depth == self.tag_depth:
            self.in_tag = False
            # 번호 형식 '[13]' -> '13', 저자-연도 형식 'Amrani et al. (2020)' -> 'amrani2020'
            number = re.search(r"\d+", self.tag_text)
            self.cur["num"] = author_year(self.tag_text) or (number.group() if number else None)
        if self.block is not None and self.depth == self.block_depth:
            self.cur["blocks"].append(" ".join("".join(self.block).split()))
            self.block = None
        if self.depth == 0:
            self.items.append(self.cur)
            self.cur = None
        else:
            self.depth -= 1

    def handle_data(self, data):
        if self.in_tag:
            self.tag_text += data
        if self.block is not None:
            self.block.append(data)


def title_of(blocks: list) -> str:
    if len(blocks) >= 2:  # 저자 / 제목 / 학회가 칸으로 나뉜 형식
        # 저자-연도 형식은 제목 칸에 학회가 붙어 있어(Title. In BMVC) 첫 마침표 뒤를 버립니다.
        return clean(re.split(r"\.\s", blocks[1].rstrip(". "), maxsplit=1)[0])
    text = blocks[0] if blocks else ""
    quoted = re.search(r"“([^”]{10,300})”", text)
    if quoted:  # IEEE 형식 'A. Author, “Title,” in Proceedings ...'. 따옴표 안이 제목입니다.
        return clean(quoted.group(1).rstrip(" ,."))
    if ": " in text:  # 'Authors: Title. In: ...'
        return clean(re.split(r"\.\s", text.split(": ", 1)[1], maxsplit=1)[0])
    parts = re.split(r"\.\s", text)  # 'Authors. Title. Venue'
    return clean(parts[1] if len(parts) > 1 else text)


def bibliography(html_path: Path) -> dict:
    """번호 -> 참고문헌 제목. HTML이 없으면 빈 사전."""
    if not html_path or not html_path.exists():
        return {}
    parser = _Bib()
    parser.feed(html_path.read_text(encoding="utf-8"))
    return {i["num"]: title_of(i["blocks"]) for i in parser.items if i["num"]}


def author_year(text: str):
    """'Bain et al., 2021', 'Amrani et al. (2020)', 'Xu et al. (2021a)' -> 'bain2021', 'amrani2020', 'xu2021a'.
    연도와 글자가 함께 없으면 None."""
    text = " ".join(text.split())
    year = re.search(r"((?:19|20)\d{2}[a-z]?)\)?\s*$", text) or re.search(r"(?:19|20)\d{2}[a-z]?", text)
    if not year or not re.search(r"[A-Za-z]{2}", text[:year.start()]):
        return None
    surname = re.split(r"\s+et\s+al|\s+and\s+|\s*&\s*|,|\(", text[:year.start()])[0]
    return key(surname).replace("+", "") + (year.group(1) if year.lastindex else year.group()) if key(surname) else None


def citations(name: str, source: str) -> list:
    """이름 바로 뒤의 인용. 번호 형식 [n] 또는 [n, m], 저자-연도 형식 (Bain et al., 2021; ...).
    표의 첫 칸을 먼저 봅니다. 이름 뒤에는 BERT-wwm, ViT-B/32처럼 -나 /로 시작하는 꼬리만 허용합니다.
    CLIP이 CLIP4Clip이나 ClipBERT, X-CLIP의 인용을, VSE가 VSE++의 인용을 가져가지 않게 합니다.
    꼬리 없는 이름을 먼저 찾습니다(표의 CLIP-straight [33]보다 본문의 CLIP [34])."""
    def parse(found, kind):
        if kind == "numeric":
            return [n.strip() for n in found.group(1).split(",") if n.strip()]
        return [k for k in (author_year(part) for part in found.group(1).split(";")) if k]

    firsts = [line.strip("|").split("|")[0] for line in source.split("\n") if line.startswith("|")]
    for tail in (r"", r"(?:[\-/][\w\-./]{0,11})?"):
        head = r"(?<![A-Za-z0-9\-])" + re.escape(name) + tail + r"\s?"
        patterns = (("numeric", head + r"\[([\d,\s]+)\]"),
                    ("authored", head + r"\(([^()|\n]{3,80}?(?:19|20)\d{2}[a-z]?)\)"))
        for first in firsts:
            for kind, pattern in patterns:
                found = re.match(r"\s*" + pattern, first, re.I)
                if found and parse(found, kind):
                    return parse(found, kind)
        for kind, pattern in patterns:
            found = re.search(pattern, source, re.I)
            if found and parse(found, kind):
                return parse(found, kind)
    return []


CITED_TAIL = re.compile(r"\s*\(([^()]{3,80}?(?:19|20)\d{2}[a-z]?)\)\s*$")
NUMBERED_TAIL = re.compile(r"\s*\[([\d,\s]+)\]\s*$")


def split_cited(name: str) -> tuple:
    """모델이 이름에 인용을 붙여 옮긴 경우. 'CLIP4Clip (Luo et al., 2021)' -> ('CLIP4Clip', ['luo2021']),
    'CLIP4Clip [76]' -> ('CLIP4Clip', ['76']). 수치 출처 표시(†, *)도 이름에서 뗍니다. 인용이 없으면 (name, [])."""
    found = CITED_TAIL.search(name)
    cites = [k for k in (author_year(p) for p in found.group(1).split(";")) if k] if found else []
    if not cites:
        found = NUMBERED_TAIL.search(name)
        cites = [n.strip() for n in found.group(1).split(",") if n.strip()] if found else []
    if not cites:
        return name, []
    return name[:found.start()].strip().rstrip("†‡*§¶ ").strip() or name, cites


def link(name: str, source: str, bib: dict) -> dict:
    """{'cites': [...], 'title': 참고문헌 제목 또는 None, 'base': 인용을 뗀 이름}"""
    base, inline = split_cited(name)
    nums = inline or citations(name, source)
    name = base
    titles = [bib[n] for n in nums if n in bib]
    # 번호가 여럿이면 이름이 제목에 낱말로 들어 있을 때만 고릅니다(ViT가 ViViT에 걸리지 않게).
    word = re.compile(r"(?<![a-z0-9])" + re.escape(name.lower()) + r"(?![a-z0-9])")
    picked = titles if len(titles) == 1 else [t for t in titles if word.search(t.lower())]
    return {"cites": nums, "title": picked[0] if len(picked) == 1 else None, "base": base}


def title_key(title: str) -> str:
    """제목 앞의 짧은 이름을 뗀 key. 'TACO: Token-aware ...'와 'Token-aware ...'가 같아집니다."""
    head, sep, rest = title.partition(":")
    if sep and len(head.split()) <= 3 and len(key(rest)) >= 20:
        title = rest
    return key(title)


def title_head(title: str):
    """'CLIP2TV: An empirical study ...' -> 'clip2tv'. 콜론 앞이 세 낱말 이하일 때만."""
    head, sep, rest = title.partition(":")
    return key(head) if sep and len(head.split()) <= 3 and len(key(head)) >= 3 else None


PREFIX = 30  # 제목 key가 이 길이 이상 앞부분이 같고
EXTRA = 15   # 남는 부분이 이 길이 이하면 같은 문헌(판에 따라 '... and Captioning'이 붙음)
# 남는 부분이 길면 다른 논문입니다(MDMMT와 'MDMMT-2: ..., One More Step Towards Generalization').


def same_title(a: str, b: str) -> bool:
    short, long = sorted((a, b), key=len)
    return a == b or (len(short) >= PREFIX and long.startswith(short) and len(long) - len(short) <= EXTRA)


def resolve(mentions: list, corpus: dict) -> dict:
    """언급마다 대상 id를 정합니다.

    mentions: [{'paper', 'name', 'title'}]  (title은 link()의 참고문헌 제목 또는 None)
    corpus:   {'titles': {title_key: arxiv}, 'names': {제안 방법 이름 key: arxiv}}
    돌려줌:   {(paper, name): 대상 id}. 코퍼스 논문의 방법은 'paper:<arxiv>'.
    """
    # 같은 문헌의 다른 판 제목은 가장 짧은 key로 모읍니다.
    keys = sorted({title_key(m["title"]) for m in mentions if m["title"]} | set(corpus["titles"]), key=len)
    canonical = {}
    for k in keys:
        # 코퍼스 논문 두 편의 제목은 서로 묶지 않습니다.
        canonical[k] = next((s for s in keys if len(s) < len(k) and same_title(s, k)
                             and not (s in corpus["titles"] and k in corpus["titles"])), k)
    corpus_titles = {}
    for k, arxiv in corpus["titles"].items():
        corpus_titles[canonical[k]] = arxiv

    target, groups, untitled = {}, defaultdict(list), []
    for m in mentions:
        ref = canonical[title_key(m["title"])] if m["title"] else None
        arxiv = corpus_titles.get(ref) if ref else None
        # 판마다 제목이 바뀐 코퍼스 논문(CLIP2TV)은 콜론 앞 이름이 같으면 같은 논문입니다.
        if ref and arxiv is None:
            arxiv = corpus.get("heads", {}).get(title_head(m["title"]))
        # 이름만으로 코퍼스 논문에 잇는 것은 참고문헌이 없을 때뿐입니다.
        # CLIP [39]처럼 다른 문헌을 가리키는 이름이 같은 이름의 코퍼스 방법에 붙지 않게 합니다.
        if arxiv is None and not ref and key(m["name"]) in corpus["names"]:
            arxiv = corpus["names"][key(m["name"])]
        if arxiv:
            target[(m["paper"], m["name"])] = f"paper:{arxiv}"
        elif ref:
            groups[ref].append(m)
        else:
            untitled.append(m)

    for ref, group in groups.items():
        # 약어가 다른 이름의 머리글자와 같으면 같은 이름으로 봅니다(SSB와 Support-set Bottleneck).
        keys = {key(m["name"]) for m in group}
        norm = {m["name"]: next((k for k in keys if k == initials(m["name"]) and k != key(m["name"])),
                                key(m["name"])) for m in group}
        per_paper = defaultdict(set)
        for m in group:
            per_paper[m["paper"]].add(norm[m["name"]])
        # 각 논문에서 그 문헌을 혼자 쓰는 이름은 그 문헌의 방법으로 함께 묶습니다(SSB와 SupportSet).
        # 혼자가 아닌 이름은 이름별로 따로 두되, 혼자 쓰인 이름과 같으면 그쪽에 붙습니다.
        sole = {norm[m["name"]] for m in group if len(per_paper[m["paper"]]) == 1}
        for m in group:
            main = len(per_paper[m["paper"]]) == 1 or norm[m["name"]] in sole
            target[(m["paper"], m["name"])] = f"ref:{ref[:80]}" if main else f"ref:{ref[:80]}#{norm[m['name']]}"

    # 인용 없이 이름만 쓴 언급은, 다른 논문들이 같은 이름을 인용해 한 대상으로 이었을 때만 그 대상에 붙입니다.
    # 표의 이름 끝에 수치 출처를 뜻하는 위 첨자가 붙은 경우(CLIP4Clip 표의 Frozenf, CEb, MMTp)는
    # 그대로 맞는 대상이 없을 때만 마지막 소문자 하나를 떼고 같은 기준으로 다시 봅니다.
    for m in untitled:
        found = by_name(key(m["name"]), mentions, target)
        if not found and re.search(r"[a-z]$", m["name"]) and len(key(m["name"])) > 2:
            found = by_name(key(m["name"])[:-1], mentions, target)
        target[(m["paper"], m["name"])] = found or f"name:{key(m['name'])}"
    return target


def by_name(k: str, mentions: list, target: dict):
    """같은 이름이 인용과 함께 쓰인 논문들이 가리킨 대상. 2편 이상이고 그 이름을 인용한 논문의 2/3 이상이어야 합니다.
    코퍼스 논문의 방법은 경쟁하는 대상이 없으면 1편이어도 씁니다. 확실하지 않으면 None."""
    papers = defaultdict(set)
    for m in mentions:
        t = target.get((m["paper"], m["name"]))
        if m["title"] and t and "#" not in t and key(m["name"]) == k:
            papers[t].add(m["paper"])
    if not papers:
        return None
    best = max(sorted(papers), key=lambda t: len(papers[t]))
    total = len(set().union(*papers.values()))
    if len(papers[best]) >= 2 and 3 * len(papers[best]) >= 2 * total:
        return best
    if len(papers) == 1 and best.startswith("paper:"):
        return best
    return None


def initials(name: str) -> str:
    """Support-set Bottleneck -> ssb"""
    return "".join(w[0] for w in re.split(r"[\s\-_/]+", name.lower()) if w and w[0].isalnum())

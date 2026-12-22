"""5단계 평가 질문 읽기, 점검, 요청 만들기. 프로젝트 환경에서 돌립니다.

    uv run python finetune/evalset.py dev <출력 폴더>      # dev.jsonl (요청과 정답)
    uv run python finetune/evalset.py dev <출력 폴더> v1   # dev_v1.jsonl (설명을 덧붙인 프롬프트)

질문 파일의 형식은 data/finetune/dev.txt 머리말에 있습니다. 요청은 에이전트가 질의를 고를 때와 같은 프롬프트입니다.
"""
import difflib
import json
import re
import sys
from pathlib import Path

from paper_research_agent import agents, kb_ask, reading

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "finetune"
DIRECTIONS = {"t": "text-to-video", "v": "video-to-text"}


def guide(version: str, kb) -> str:
    """프롬프트 기준선의 변형. v1: 읽는 법, v2: v1 + 영어 이름, v3: v2 + 방법 이름 목록(에이전트에 넣은 것)."""
    if not version:
        return ""
    assert version in ("v1", "v2", "v3"), version
    methods = reading.method_table(kb)["reported"] if version == "v3" else None
    return kb_ask.reading_guide(methods, english_names=version != "v1")


def squash(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", text.lower())


def split_name(spec: str) -> tuple:
    """"X-Pool=엑스풀" -> ("X-Pool", "엑스풀"), "X-Pool" -> ("X-Pool", "X-Pool"), "-" -> (None, None)."""
    if spec == "-":
        return None, None
    name, _, written = spec.partition("=")
    return name, written or name


def load(name: str, kb) -> list:
    rows, intent, category = [], None, None
    for number, line in enumerate((DATA / f"{name}.txt").read_text(encoding="utf-8").splitlines(), 1):
        head = re.match(r"# (comparison|relation|explanation)/(\w+)$", line)
        if head:
            intent, category = head.groups()
            continue
        if not line.strip() or line.startswith("#"):
            continue
        parts = [x.strip() for x in line.split(" | ")]
        if intent == "comparison":
            tool, method, other, dataset, metric, direction, question = parts
        elif intent == "relation":
            tool, method, question = parts
            other = dataset = metric = direction = "-"
        else:
            method, question = parts
            tool, other, dataset, metric, direction = "describe", "-", "-", "-", "-"
        assert tool in agents.INTENT_TOOLS[intent], (name, number, tool)
        gold = {"tool": tool, "metric": f"R@{metric}" if metric != "-" else "R@1",
                "direction": DIRECTIONS.get(direction, "text-to-video")}
        entity = {}
        for field, spec in (("method", method), ("other_method", other), ("dataset", dataset)):
            canonical, written = split_name(spec)
            gold[field] = written
            entity[field] = None
            if canonical:
                entity[field] = (kb.dataset if field == "dataset" else kb.method)(canonical)
                assert entity[field], (name, number, "not in KB", canonical)
                assert squash(written) in squash(question), (name, number, "name not in question", written)
        rows.append({"id": f"{name[0]}{len(rows) + 1:03d}", "intent": intent, "category": category, "question": question,
                     "gold": gold, "entity": entity})
    return rows


def requests(rows: list, kb, version: str = "") -> list:
    out, extra = [], guide(version, kb)
    for r in rows:
        system, user, schema = kb_ask.plan_prompt(kb, r["question"], tools=agents.tool_set(r["intent"], hints=True, chain=True),
                                                  guide=extra)
        out.append({**r, "system": system, "user": user, "schema": schema})
    return out


def known_questions() -> list:
    """겹치면 안 되는 기존 질문: Router 예시/dev/test, 에이전트 평가 질문(5단계에서 만든 questions_5*는 제외)."""
    out = []
    for path in (ROOT / "data" / "router").iterdir():
        if path.suffix == ".txt":
            out += [x for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
        else:
            out += [e["question"] for e in json.loads(path.read_text(encoding="utf-8"))]
    for path in (ROOT / "data" / "agent").glob("*.json"):
        if path.name.startswith("questions_5"):
            continue
        out += [e["question"] for e in json.loads(path.read_text(encoding="utf-8"))]
    return out


def overlaps(rows: list, others: list, threshold: float = 0.9) -> list:
    """(질문, 비슷한 기존 질문, 비율). 띄어쓰기와 부호를 뺀 글자 비교입니다."""
    keyed = [(squash(o), o) for o in others]
    out = []
    for r in rows:
        q = squash(r["question"])
        for k, o in keyed:
            matcher = difflib.SequenceMatcher(None, q, k)
            if matcher.real_quick_ratio() >= threshold and matcher.ratio() >= threshold:
                out.append((r["question"], o, round(matcher.ratio(), 2)))
                break
    return out


def main() -> None:
    name, folder = sys.argv[1], Path(sys.argv[2])
    version = sys.argv[3] if len(sys.argv) > 3 else ""
    kb = kb_ask.KnowledgeBase()
    rows = load(name, kb)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_{version}" if version else name
    with open(folder / f"{stem}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in requests(rows, kb, version))
    counts = {}
    for r in rows:
        counts[f"{r['intent']}/{r['category']}"] = counts.get(f"{r['intent']}/{r['category']}", 0) + 1
    print(name, len(rows), counts)


if __name__ == "__main__":
    main()

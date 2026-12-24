"""논문 원문의 표에서 MdR(중앙값 순위)과 MnR(평균 순위)을 읽어 지식 베이스의 결과 행에 잇습니다. 모델은 쓰지 않습니다.

    uv run python -m paper_research_agent.rank_metrics     # kb/rank_metrics.json을 다시 만듦(원문 raw/parsed 필요)

- kb.json의 결과 행마다 근거 표에서 R@1, R@5, R@10이 같은 행을 찾고, 그 행의 MdR, MnR 칸을 읽습니다.
- 원문 변환에서 표 제목이 떨어져 번호로 찾지 못하면, 번호 없는 표에서 세 값이 모두 같은 행만 씁니다.
- 같은 값의 행이 여럿인데 MdR, MnR이 서로 다르면 잇지 않습니다.
kb.json과 graph.ttl은 ontology-llm-wiki와 같은 상태로 두려고, 값은 따로 둡니다.
"""
import json
import re
from pathlib import Path

from . import tables
from .kbdefs import KB, METRICS, PARSED, RANK_METRICS

FILE = KB / "rank_metrics.json"
COLUMN = {"MdR": re.compile(r"(mdr|medr|median ?r(ank)?|med r)"), "MnR": re.compile(r"(mnr|meanr|mean ?r(ank)?)")}
SHORT = {1: re.compile(r"@ ?1"), 5: re.compile(r"@ ?5"), 10: re.compile(r"@ ?10")}  # 'R@1 | @5 | @10'처럼 R을 생략한 머리


def key_of(row: dict) -> tuple:
    """결과 행의 열쇠. kb.json의 행(값이 글자)과 그래프에서 읽은 행(값이 수)이 같은 열쇠를 냅니다."""
    values = tuple(None if row.get(m) in (None, "") else float(row[m]) for m in METRICS)
    return (row["paper"], row.get("dataset_key") or row["dataset"], row["split"], row["setting"], row["direction"], values)


def columns(header: list) -> list:
    """머리 행에서 묶음마다 ({R@1, R@5, R@10 열}, {MdR, MnR 열}). R@1이 나올 때마다 새 묶음입니다."""
    labels = [tables.label_of(c) for c in header]
    hit = lambda k, rx, text: bool(rx.search(text) or SHORT[k].fullmatch(text))
    starts = [i for i, l in enumerate(labels) if hit(1, tables.R1, l)]
    out = []
    for n, start in enumerate(starts):
        span = range(start, starts[n + 1] if n + 1 < len(starts) else len(labels))
        recall = [next((i for i in span if hit(k, rx, labels[i])), None)
                  for k, rx in ((1, tables.R1), (5, tables.R5), (10, tables.R10))]
        ranks = {m: next((i for i in span if rx.fullmatch(re.sub(r"[^a-z ]", "", labels[i]).strip())), None)
                 for m, rx in COLUMN.items()}
        out.append((recall, ranks))
    return out


def find(table: dict, want: list, need: int) -> set:
    """표에서 want(R@1, R@5, R@10)와 need개 이상 겹치고 어긋나는 값이 없는 행의 (MdR, MnR) 집합."""
    found, rows = set(), table["rows"]
    heads = [i for i, row in enumerate(rows) if columns(row)]
    for n, h in enumerate(heads):
        for recall, ranks in columns(rows[h]):
            if not any(i is not None for i in ranks.values()):
                continue
            for row in rows[h + 1:heads[n + 1] if n + 1 < len(heads) else None]:
                for shift in range(-3, 4):  # 합쳐진 셀 때문에 칸이 밀린 행
                    at = lambda i: tables.value(row[i + shift]) if i is not None and 0 <= i + shift < len(row) else None
                    pairs = [(a, b) for a, b in zip(map(at, recall), want) if a is not None and b is not None]
                    if len(pairs) >= need and all(a == b for a, b in pairs):
                        found.add((at(ranks["MdR"]), at(ranks["MnR"])))
    return found - {(None, None)}


def build() -> list:
    results = json.loads((KB / "kb.json").read_text(encoding="utf-8"))["results"]
    cache, out, seen = {}, [], set()
    for r in results:
        path = PARSED / f'{r["paper"]}.md'
        if r["paper"] not in cache:
            cache[r["paper"]] = tables.tables(path.read_text(encoding="utf-8"))
        number = (re.search(r"Table\s*([\dIVX]+)", r["table"] or "") or [None, None])[1]
        want = [float(r[m]) if r.get(m) else None for m in METRICS]
        own = [t for t in cache[r["paper"]] if t["number"] == number]
        need = 2 if own else 3
        found = set().union(*(find(t, want, need) for t in (own or [t for t in cache[r["paper"]] if not t["number"]])), set())
        if len(found) != 1 or key_of(r) in seen:
            continue
        seen.add(key_of(r))
        md, mn = found.pop()
        out.append({**{k: r.get(k) for k in ("paper", "dataset_key", "split", "setting", "direction", *METRICS)},
                    "MdR": md, "MnR": mn, "table": r["table"]})
    return out


def load(path: Path = FILE) -> dict:
    """{key_of(행): {'MdR': 값 또는 None, 'MnR': ...}}. 파일이 없으면 빈 사전."""
    if not path.exists():
        return {}
    return {key_of(r): {m: r[m] for m in RANK_METRICS} for r in json.loads(path.read_text(encoding="utf-8"))}


def main() -> None:
    rows = build()
    FILE.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)}행, " + ", ".join(f"{m} {sum(r[m] is not None for r in rows)}" for m in RANK_METRICS)
          + f", 논문 {len({r['paper'] for r in rows})}편")


if __name__ == "__main__":
    main()

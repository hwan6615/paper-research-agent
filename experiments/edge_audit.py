"""지식 그래프의 관계(kb/kb.json의 edges)를 원문과 대조합니다. 모델은 쓰지 않습니다.

  python experiments/edge_audit.py               비교 관계마다 코드로 확인하고 eval/runs/edge_audit/audit.jsonl에 저장
  python experiments/edge_audit.py --selftest 1  확인한 관계에 오류를 넣어 찾는지 봄(끝 숫자는 seed)
  python experiments/edge_audit.py --missing     비교 표에 있는데 그래프에 없는 이름을 찾음

비교 관계는 아래가 모두 맞으면 confirmed, 하나라도 확인하지 못하면 read(원문을 읽어야 함)입니다.
  row    적힌 번호의 표에 그 이름의 행(또는 이름 열)이 있음
  ref    그 이름에 붙은 인용의 참고문헌 제목이 이어진 대상과 같음(인용이 없으면 확인하지 못함)
  value  그 행의 수치가 다른 대상의 수치로만 알려진 것이 아님
기반 관계는 문장이 원문에 있는지만 코드로 보고, 뜻은 모두 읽어서 판정합니다(고친 것은 kb/corrections.json의 edges에 있음).
참고문헌은 ontology-llm-wiki의 raw/에 있는 HTML에서 읽습니다.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict

import wiki_audit as W
from paper_research_agent import names, tables as T

OUT = W.ROOT / "eval/runs/edge_audit"
KB = json.loads((W.ROOT / "kb/kb.json").read_text(encoding="utf-8"))
RAW = W.ROOT.parent / "ontology-llm-wiki/raw"
CITE = re.compile(r"\[[\d,\s]+\]|\([^()]*(?:19|20)\d{2}[a-z]?[^()]*\)|\{\}|[*†‡§]|\^\{?\w+\}?")
ROMAN = {r: str(i) for i, r in enumerate("I II III IV V VI VII VIII IX X XI XII XIII XIV XV".split(), 1)}
bare = lambda s: names.key(CITE.sub(" ", CITE.split(s.strip())[0] or s))  # 'MMT [24] ECCV20' -> mmt
number = lambda s: ROMAN.get(s, s)


def sources() -> dict:
    out = {}
    for p in KB["papers"]:
        html = next(iter(sorted(RAW.glob(f"{p}v*/{p}v*.html"))), None)
        text = (W.PARSED / f"{p}.md").read_text(encoding="utf-8")
        out[p] = {"text": text, "tables": T.tables(text), "bib": names.bibliography(html) if html else {}, "records": W.source_records(text)}
    return out


def cited(cell: str) -> list:
    nums = [n.strip() for g in re.findall(r"\[([\d,\s]+)\]", cell) for n in g.split(",") if n.strip()]
    return nums or [k for k in (names.author_year(x) for g in re.findall(r"\(([^()]*(?:19|20)\d{2}[a-z]?)\)", cell) for x in g.split(";")) if k]


def is_target(title: str, target: str) -> bool:
    if target.startswith("paper:"):
        return names.same_title(names.title_key(title), names.title_key(KB["papers"][target[6:]]["title"]))
    return target.startswith("ref:") and names.title_key(title)[:80] == target[4:].split("#")[0]


def find_rows(name: str, table: dict) -> list:
    """이름이 같은 칸(첫 네 칸과 머리 행)이 있는 행과 그 칸."""
    k = bare(name)
    out = []
    for n, row in enumerate(table["rows"]):
        cells = row if n < 2 else row[:4]
        hit = next((c for c in cells if k and (bare(c) == k or names.key(c) == names.key(name))), None)
        if hit is not None:
            out.append((row, hit))
    return out


def triples(source: dict) -> dict:
    """(R@1, R@5, R@10) -> 그 수치가 적힌 대상들. 관계로 이어진 행과 그래프의 결과에서 모읍니다."""
    known = defaultdict(lambda: defaultdict(set))
    for r in KB["results"]:
        if r.get("R@1") and r.get("R@5"):
            known[(float(r["R@1"]), float(r["R@5"]))][r["method"]].add(r["paper"])
    for e in KB["edges"]:
        if e["relation"] == "compared_with":
            for v in values_of(e["name_in_paper"], source[e["paper"]], e["evidence"]):
                known[v][e["to"]].add(e["paper"])
    return known


def values_of(name: str, s: dict, evidence: str) -> set:
    want = number(re.sub(r"^Table\s*", "", evidence).strip())
    return {(r["values"]["R1"], r["values"]["R5"]) for r in s["records"]
            if r["table"] and number(r["table"]) == want and r["values"].get("R1") and r["values"].get("R5")
            and bare(name) in {bare(c) for c in r["label"].split(" | ")}}


def check(e: dict, source: dict, known: dict) -> dict:
    s, why, title = source[e["paper"]], [], None
    want = [number(n) for n in re.findall(r"Table\s*([\dIVX]+)", e["evidence"])]
    rows = [h for t in s["tables"] if t["number"] and number(t["number"]) in want for h in find_rows(e["name_in_paper"], t)]
    if not rows:  # 표 번호를 읽지 못한 표(HTML의 작은 표 등)에 있으면 행은 확인한 것으로 봄
        rows = [h for t in s["tables"] if not t["number"] for h in find_rows(e["name_in_paper"], t)]
    if not rows:
        elsewhere = [t["number"] for t in s["tables"] if find_rows(e["name_in_paper"], t)]
        why.append(f"row: not in {e['evidence']}, found in {elsewhere}")
    keys = cited(rows[0][1]) if rows else []
    keys = keys or cited(e["name_in_paper"]) or e.get("cites") or []
    titles = [s["bib"][k] for k in keys if k in s["bib"]]
    if e["to"].startswith("name:"):
        why.append(f"ref: linked to a bare name, cites {titles}")
    elif not titles:
        why.append("ref: no citation")
    elif not any(is_target(t, e["to"]) for t in titles):
        why.append(f"ref: {titles} is not the target")
    for v in sorted(values_of(e["name_in_paper"], s, e["evidence"])):
        others = {t: p for t, p in known[v].items() if t != e["to"]}
        if others and not known[v].get(e["to"], set()) - {e["paper"]}:
            why.append(f"value: {v} is also {({t: sorted(p) for t, p in others.items()})}")
    return {"status": "read" if why else "confirmed", "why": why, "row": " | ".join(rows[0][0])[:160] if rows else ""}


def audit() -> tuple:
    source = sources()
    known = triples(source)
    out = []
    for n, e in enumerate(KB["edges"]):
        if e["relation"] == "compared_with":
            r = check(e, source, known)
        else:
            q = names.key(e["evidence"].split('"', 1)[1])[:60]
            r = {"status": "read", "why": ["quote found" if q in names.key(source[e["paper"]]["text"]) else "quote missing"], "row": ""}
        out.append({"n": n, **{k: e[k] for k in ("paper", "relation", "name_in_paper", "to", "evidence")}, **r})
    return out, source, known


def selftest(seed: int) -> None:
    out, source, known = audit()
    good = [KB["edges"][r["n"]] for r in out if r["status"] == "confirmed"]
    rng = random.Random(seed)
    targets = sorted({e["to"] for e in good})
    kinds = {"target": lambda e: {**e, "to": rng.choice([t for t in targets if t != e["to"]])},
             "table": lambda e: {**e, "evidence": f"Table {rng.choice([n for n in map(str, range(1, 13)) if f'Table {n}' != e['evidence']])}"},
             "name": lambda e: {**e, "name_in_paper": rng.choice([x["name_in_paper"] for x in good if x["paper"] != e["paper"] and
                                names.key(x["name_in_paper"]) not in names.key(source[e["paper"]]["text"])])}}
    for kind, change in kinds.items():
        bad = [change(e) for e in rng.sample(good, 100)]
        missed = [b for b in bad if check(b, source, known)["status"] == "confirmed"]
        print(kind, f"{100 - len(missed)}/100", [(b["paper"], b["name_in_paper"], b["evidence"], b["to"][:40]) for b in missed[:6]])


def missing() -> None:
    source = sources()
    for p, s in source.items():
        mine = [e for e in KB["edges"] if e["paper"] == p]
        have = {bare(e["name_in_paper"]) for e in mine} | {names.key(e["name_in_paper"]) for e in mine}
        me = KB["methods"][f"paper:{p}"]
        own = {names.key(a) for a in [me["label"], *me["aliases"], "ours"]}
        found = defaultdict(set)
        for r in s["records"]:
            for c in r["label"].split(" | "):
                k = bare(c)
                if len(k) > 1 and not re.fullmatch(r"[\d+]*", k) and k not in have and not any(o in k for o in own if len(o) > 2):
                    titles = tuple(s["bib"].get(x, "?") for x in cited(c))
                    found[r["table"]].add((c[:50], titles[0][:70] if titles else ""))
        for t, v in found.items():
            print(p, me["label"][:25], "Table", t, sorted(v))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(int(sys.argv[-1]))
    elif "--missing" in sys.argv:
        missing()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        rows, _, _ = audit()
        (OUT / "audit.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(Counter((r["relation"], r["status"]) for r in rows))
        print(Counter(tuple(w.split(":")[0] for w in r["why"]) for r in rows if r["relation"] == "compared_with"))

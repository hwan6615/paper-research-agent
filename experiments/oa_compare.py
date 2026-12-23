"""6단계 B: Ontology Anything(OA)과 kb_build의 관계를 관계 질문 12개로 비교합니다. 규칙은 experiments/oa_eval_rules.md에 있습니다.

  python experiments/oa_compare.py pool     판정이 없는 항목을 시스템 이름 없이 섞어 eval/runs/oa_pending.json에 씁니다
  python experiments/oa_compare.py report   판정(eval/runs/oa_judgments.json)을 더해 eval/runs/oa_report.json을 씁니다

기존 판정은 refs/ontology-llm-wiki에서 읽습니다. 모델은 부르지 않습니다.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import kb_ask, names  # noqa: E402

RUNS = ROOT / "eval/runs"
REFS = ROOT / "refs/ontology-llm-wiki/eval"
PENDING, JUDGED, REPORT = RUNS / "oa_pending.json", RUNS / "oa_judgments.json", RUNS / "oa_report.json"
QIDS = [f"m{n:02}" for n in range(1, 13)]
SYSTEMS = ("kb_build", "oa", "oa_held")
OURS = {"ours", "ourmethod", "ourmodel", "ourapproach", "proposedmethod"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def spellings(name: str) -> list:
    """이름 그대로, 인용 [n]을 떼어 낸 것, 뒤의 괄호까지 떼어 낸 것."""
    bare = re.sub(r"\s*\[[^\]]*\]", "", name or "").strip()
    return list(dict.fromkeys(names.key(n) for n in (name or "", bare, re.sub(r"\s*\([^()]*\)\s*$", "", bare)) if names.key(n)))


class Linker:
    """이름을 kb.json의 방법 id로 잇습니다. 그 논문에서 kb_build가 이은 이름을 먼저 보고, 없으면 전체 별칭을 봅니다."""

    def __init__(self, kb):
        self.kb = kb
        self.local = collections.defaultdict(dict)
        for e in kb.kb["edges"]:
            for k in spellings(e["name_in_paper"]):
                self.local[e["paper"]].setdefault(k, e["to"])

    def ids(self, paper, all_names) -> list:
        found = []
        for name in all_names:
            for k in spellings(name):
                mid = self.local[paper].get(k) or self.kb.alias.get(k)
                if mid:
                    found.append(mid)
                    break
        return found

    def is_proposed(self, paper, all_names) -> bool:
        me = self.kb.kb["papers"][paper]["method"]
        own = {k for a in [self.kb.kb["methods"][me]["label"], *self.kb.kb["methods"][me]["aliases"]] for k in spellings(a)}
        return any(k in OURS or k in own for n in all_names for k in spellings(n))

    def target(self, paper, all_names):
        """(id, 보일 이름). 대표 이름을 먼저 보고 없으면 별칭. 끝내 없으면 이름으로 만든 새 id."""
        found = self.ids(paper, all_names)
        return (found[0] if found else "new:" + (spellings(all_names[0]) or ["?"])[-1]), all_names[0]


def oa_edges(linker, held: bool, use_aliases: bool = True) -> list:
    out = []
    for f in sorted((RUNS / "oa_full").glob("*.balanced.json")):
        paper, d = f.name.removesuffix(".balanced.json"), load(f)
        me = linker.kb.kb["papers"][paper]["method"]
        known = {e["id"]: [e["properties"].get("name") or "", *(e.get("aliases") or [] if use_aliases else [])]
                 for e in d["entities"]}
        rels = [(r["type"], known[r["source_id"]], known[r["target_id"]]) for r in d["relations"]]
        if held:
            rels += [(h["type"], known.get(h.get("source_id")) or [h.get("source_name") or ""],
                      known.get(h.get("target_id")) or [h.get("target_name") or ""])
                     for h in d.get("held", []) if h.get("kind") == "relation"]
        for kind, source, target in rels:
            if not linker.is_proposed(paper, source) or linker.is_proposed(paper, target[:1]):
                continue
            to, shown = linker.target(paper, target)
            if to != me and names.key(shown):
                out.append({"paper": paper, "from": me, "to": to, "relation": kind.lower(), "name": shown})
    return out


def kb_edges(kb, cited_only: bool = False) -> list:
    return [{**{k: e[k] for k in ("paper", "from", "to", "relation")}, "name": e["name_in_paper"]} for e in kb.kb["edges"]
            if e["from"] == kb.kb["papers"][e["paper"]]["method"] and e["to"] != e["from"]
            and not (cited_only and e.get("warning"))]


def answers(kb, questions, edges) -> dict:
    """질문마다 {항목: 원문에 쓰인 이름}. 들어오는 질문의 항목은 논문, 나가는 질문의 항목은 방법."""
    out = {}
    for q in questions:
        plan = q["gold_plan"]
        relation, incoming = kb_ask.RELATIONS[plan["tool"]]
        mid, found = kb.method(plan["method"]), {}
        for e in edges:
            if e["relation"] == relation and (e["to"] if incoming else e["from"]) == mid:
                found.setdefault(e["paper"] if incoming else e["to"], e["name"])
        out[q["id"]] = found
    return out


def old_verdicts(kb, linker, questions) -> tuple:
    """기존 LLM 판정(m08은 1회차만)을 항목에 붙입니다. 이어지지 않은 문장 항목은 세기만 합니다."""
    verdicts, out, unlinked = load(REFS / "llm_judge/verdicts.json"), collections.defaultdict(dict), collections.Counter()
    clash = []
    side = {q["id"]: kb_ask.RELATIONS[q["gold_plan"]["tool"]][1] for q in questions}
    paper_of = {q["id"]: kb.kb["methods"][kb.method(q["gold_plan"]["method"])]["paper"] for q in questions}
    for part in ("main", "round2"):
        for i in load(REFS / f"human/{part}/items.json"):
            qid, v = i["question_id"], verdicts.get(f"{part}:{i['id']}", {}).get("verdict")
            if qid not in side or v not in ("correct", "wrong", "unsure") or (qid == "m08" and part == "round2"):
                continue
            papers = [p for p in i["key"].split("|")[0:-1] if re.fullmatch(r"\d{4}\.\d{5}", p)]
            if side[qid]:
                item = papers[0] if len(papers) == 1 and papers[0] in kb.kb["papers"] else None
            else:
                others = [p for p in papers if p != paper_of[qid]]
                found = linker.ids(paper_of[qid], [i["text"]])
                item = kb.kb["papers"][others[0]]["method"] if len(others) == 1 and others[0] in kb.kb["papers"] else (found or [None])[0]
            if not item:
                unlinked[f"{qid} {v}"] += 1
            elif out[qid].setdefault(item, v) != v:
                clash.append((qid, item, out[qid][item], v))
                out[qid][item] = "unsure"
    return out, dict(unlinked), clash


def rows_naming(paper, all_names) -> list:
    """원문 표에서 첫 글자 칸이 그 이름으로 시작하는 행."""
    text = (ROOT / f"raw/parsed/{paper}.md").read_text(encoding="utf-8")
    keys = {k for n in all_names for k in spellings(n) if len(k) >= 2}
    out = []
    for line in text.splitlines():
        if line.startswith("|") and re.search(r"\d", line):
            cell = next((c for c in line.split("|") if re.search(r"[A-Za-z]{2}", c)), "")
            if keys & set(spellings(cell)) or any(names.key(cell).startswith(k) for k in keys if len(k) >= 4):
                out.append(line[:160])
    return out


def merged(given: dict, judged: list) -> dict:
    """판정에서 같은 방법으로 본 항목(same_as)은 모든 시스템의 답에서 한 항목으로 합칩니다."""
    same = {(j["question_id"], j["item"]): j["same_as"] for j in judged if j.get("same_as")}
    return {s: {q: {same.get((q, i), i): name for i, name in found.items()} for q, found in per.items()}
            for s, per in given.items()}


def build(cited_only=False, use_aliases=True):
    kb = kb_ask.KnowledgeBase()
    linker = Linker(kb)
    questions = [q for q in load(ROOT / "data/agent/questions.json") if q["id"] in QIDS]
    given = {"kb_build": answers(kb, questions, kb_edges(kb, cited_only)),
             "oa": answers(kb, questions, oa_edges(linker, False, use_aliases)),
             "oa_held": answers(kb, questions, oa_edges(linker, True, use_aliases))}
    return kb, questions, given, old_verdicts(kb, linker, questions)


def pool() -> None:
    kb, questions, given, (old, unlinked, clash) = build()
    pending = []
    for q in questions:
        relation, incoming = kb_ask.RELATIONS[q["gold_plan"]["tool"]]
        mid = kb.method(q["gold_plan"]["method"])
        for item in set().union(*(given[s][q["id"]] for s in SYSTEMS)) - set(old[q["id"]]):
            written = sorted({given[s][q["id"]][item] for s in SYSTEMS if item in given[s][q["id"]]})
            paper = item if incoming else kb.kb["methods"][mid]["paper"]
            m = kb.kb["methods"].get(mid if incoming else item)
            known = written + ([m["label"], *m["aliases"]] if m else [])
            pending.append({"question_id": q["id"], "question": q["question"], "relation": relation, "paper": paper,
                            "item": item, "target_written_as": written, "target_label": m["label"] if m else None,
                            "table_rows": rows_naming(paper, known)[:3] if relation == "compared_with" else []})
    pending.sort(key=lambda p: (p["question_id"], p["item"]))
    random.Random(0).shuffle(pending)
    PENDING.write_text(json.dumps(pending, ensure_ascii=False, indent=1), encoding="utf-8")
    print("판정할 항목", len(pending), dict(collections.Counter(p["question_id"] for p in pending)))
    print("항목으로 이어지지 않은 기존 판정", unlinked, "/ 어긋난 기존 판정", clash)


def score(given, verdict, sample, system) -> tuple:
    right = wrong = total = 0
    for q in sample:
        mine = [verdict[q][i] for i in given[system][q]]
        right += mine.count("correct")
        wrong += mine.count("wrong")
        total += sum(v == "correct" for v in verdict[q].values())
    p, r = (right / (right + wrong) if right + wrong else None), (right / total if total else None)
    return p, r, (2 * right / (right + wrong + total) if right + wrong + total else None)


def table(given, verdict, qids, rounds=10000) -> dict:
    out = {}
    for s in SYSTEMS:
        votes = collections.Counter(verdict[q][i] for q in qids for i in given[s][q])
        out[s] = {"items": sum(votes.values()), **votes,
                  **dict(zip(("precision", "recall", "f1"), (round(x, 3) if x is not None else None
                                                              for x in score(given, verdict, qids, s))))}
    rng, diffs = random.Random(0), collections.defaultdict(list)
    for _ in range(rounds):
        sample = [rng.choice(qids) for _ in qids]
        base = score(given, verdict, sample, "kb_build")
        for s in SYSTEMS[1:]:
            for name, a, b in zip(("precision", "recall", "f1"), score(given, verdict, sample, s), base):
                if a is not None and b is not None:
                    diffs[s, name].append(a - b)
    for (s, name), d in diffs.items():
        d.sort()
        out[s][f"{name}_minus_kb_build"] = [round(out[s][name] - out["kb_build"][name], 4),
                                            round(d[int(.025 * len(d))], 4), round(d[int(.975 * len(d)) - 1], 4)]
    return out


def report() -> None:
    judged = load(JUDGED)
    result = {}
    for label, options in (("main", {}), ("kb_build에서 인용 없는 행 제외", {"cited_only": True}),
                           ("OA의 별칭을 쓰지 않음", {"use_aliases": False})):
        kb, questions, given, (old, _, _) = build(**options)
        given = merged(given, judged)
        verdict = {q["id"]: dict(old[q["id"]]) for q in questions}
        for j in judged:
            verdict[j["question_id"]].setdefault(j.get("same_as", j["item"]), j["verdict"])
        for q in QIDS:  # 별칭을 쓰지 않으면 새 id가 생길 수 있음: 판정 없는 것은 모르겠음으로 두고 셉니다
            for s in SYSTEMS:
                for i in given[s][q]:
                    if i not in verdict[q]:
                        assert label != "main", (q, i)
                        verdict[q][i] = "unsure"
        kinds = {q["id"]: kb_ask.RELATIONS[q["gold_plan"]["tool"]][0] for q in questions}
        result[label] = {"all": table(given, verdict, QIDS)}
        for kind in ("compared_with", "builds_on"):
            result[label][kind] = table(given, verdict, [q for q in QIDS if kinds[q] == kind])
        result[label]["questions"] = {q: {**{s: dict(collections.Counter(verdict[q][i] for i in given[s][q])) for s in SYSTEMS},
                                         "correct_pool": sum(v == "correct" for v in verdict[q].values()),
                                         "both": len(set(given["kb_build"][q]) & set(given["oa"][q]))} for q in QIDS}
    failed = {}
    for f in sorted((RUNS / "oa_full").glob("*.balanced.json")):
        n = sum(h.get("kind") == "chunk" for h in load(f).get("held", []))
        if n:
            failed[f.name.removesuffix(".balanced.json")] = n
    result["papers"], result["failed_chunks"] = len(list((RUNS / "oa_full").glob("*.balanced.json"))), failed
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"pool": pool, "report": report}[sys.argv[1]]()

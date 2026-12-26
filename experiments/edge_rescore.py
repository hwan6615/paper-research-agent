"""저장된 답을 관계를 고친 그래프의 정답으로 다시 채점합니다(2026-12-26). 모델은 쓰지 않습니다.

  python experiments/edge_rescore.py    결과를 화면과 eval/runs/edge_rescore/report.json에 냅니다

네 가지로 채점합니다.
  A  측정 당시의 그래프와 조회 상한. 문서의 점수(각 평가의 report.json)와 같아야 하고, 다르면 멈춤
  L  A의 그래프 + 지금의 조회 상한. A와의 차이가 조회 상한의 영향
  B  고친 그래프, 전체 질문(정답이 비게 된 질문은 제외)
  C  고친 그래프, 관계를 고쳐 정답이 바뀐 질문을 제외
합친 대상을 인용한 옛 답(UniVL (FT-Joint), 2020)은 합친 이름으로 읽습니다.
옛 그래프는 git show 86543cd:kb/kb.json(과 graph.ttl), e28e4a5의 것을 eval/runs/edge_rescore/kb_<커밋>/에 꺼내 둡니다.
"""
import json

import cap_eval as Cap
import chain_eval as C
import fair_eval as Fair
import name_eval as Name
import rerun_eval as R
import variance_eval as V
from paper_research_agent import agent_eval as AE, answer_score, kb_ask, names

OUT = V.ROOT / "eval/runs/edge_rescore"
RUNS = V.ROOT / "eval/runs"
HERE, plain_key = kb_ask.KB, AE.method_key


def load_kb(folder) -> kb_ask.KnowledgeBase:
    kb_ask.KB = folder
    try:
        return kb_ask.KnowledgeBase()
    finally:
        kb_ask.KB = HERE


KBS = {"86543cd": load_kb(OUT / "kb_86543cd"), "e28e4a5": load_kb(OUT / "kb_e28e4a5"), "new": load_kb(HERE)}


def merged() -> dict:
    """합쳐서 없어진 대상의 이름 키 -> 합친 대상의 이름 키."""
    old = {**KBS["86543cd"].kb["methods"], **KBS["e28e4a5"].kb["methods"]}  # LAFF와 MDMMT는 e28e4a5에서 이미 합쳤음
    new, out = KBS["new"].kb["methods"], {}
    shown = lambda m: names.key(m["label"] + (f' ({m["paper"]})' if m["paper"] else ""))
    for c in json.loads((HERE / "corrections.json").read_text(encoding="utf-8"))["edges"]:
        to = c.get("set", {}).get("to")
        if to and c["match"]["to"] not in new and c["match"]["to"] in old:
            out[shown(old[c["match"]["to"]])] = shown(new[to])
    return out


MERGED = merged()


class Grade:
    """한 그래프와 상한으로 채점. conclusion이면 값, 비교, 1위는 결론으로, 나머지는 인용한 방법의 F1로."""
    def __init__(self, kb: str, full: bool, same: bool):
        self.kb, self.full, self.same, self.fixed = KBS[kb], full, same, kb == "new"
        self.scorer, self.golds, self.done = answer_score.Scorer(self.kb), {}, {}

    def use(self):
        kb_ask.FULL_LISTS, kb_ask.SAME_NAME = self.full, self.same
        AE.method_key = (lambda r: MERGED.get(plain_key(r), plain_key(r))) if self.fixed else plain_key

    def gold(self, e: dict) -> set:
        self.use()
        key = e["question"]
        if key not in self.golds:
            self.golds[key] = AE.gold(self.kb, e)["keys"]
        return self.golds[key]

    def __call__(self, e: dict, r: dict, conclusion: bool) -> float:
        k = (e["question"], r["answer"], str(r["drafts"][-1]["given"]) if r["drafts"] else "", conclusion)
        if k not in self.done:
            self.done[k] = self.grade(e, r, conclusion)
        return self.done[k]

    def grade(self, e: dict, r: dict, conclusion: bool) -> float:
        want = self.gold(e)
        if conclusion and answer_score.question_of(e):
            return float(self.scorer.score(e, r["answer"])["ok"])
        return AE.score(self.cited(r), want)["f1"]

    def cited(self, r: dict) -> set:
        d = r["drafts"][-1] if r["drafts"] else None
        return AE.cited_keys(r["answer"], d["given"], d["pages"]) if d else set()


def sets():
    """이름, 질문, 앞/뒤 조건의 기록, 결론 채점인가, (측정 때 그래프, 상한, 이름 고침), 문서의 (앞, 뒤, 차이)."""
    fix = lambda n, c, k: [AE.read_run(RUNS / f"after_fix/{n}_{c}_s{s}.jsonl") for s in range(1, k + 1)]
    doc = json.loads((RUNS / "after_fix/report.json").read_text(encoding="utf-8"))
    pick = lambda x: tuple(x[k]["mean"] for k in ("first", "second", "diff"))
    old = ("86543cd", False, False)
    for n, k in (("3-4", 2), ("3-4b", 2), ("4", 2), ("5b", 3)):
        file, suite, (a, b), _, _ = R.PLAN[n]
        qs = AE.load_questions(R.DATA / file)
        runs = fix(n, a, k), fix(n, b, k)
        yield f"{n} 전체", qs, *runs, False, old, pick(doc[n]["f1"])
        for g, m in AE.SUITES[suite].get("groups", {}).items():
            yield f"{n} {g}", [e for e in qs if m(e)], *runs, False, old, pick(doc[n]["groups"][g])
        if n in ("4", "5b"):
            x = json.loads((RUNS / "rescore.json").read_text(encoding="utf-8"))[f"{n[0]}단계 새 측정"]["전체"]["new"]
            yield f"{n} 전체 (결론 채점)", qs, *runs, True, old, (x["first"], x["second"], x["diff"])
    rep = lambda f: {x["set"]: (x["before"], x["after"], x["diff"]) for x in json.loads((RUNS / f / "report.json").read_text(encoding="utf-8")) if "diff" in x}
    doc, qs = rep("chain"), C.load("questions_chain")
    run = lambda m, n, c, seeds: [AE.read_run(m.path_of(n, c, s)) for s in seeds]
    for n, sub in (("새 두 단계 질문", [e for e in qs if e.get("gold_steps")]), ("새 한 단계 질문", [e for e in qs if not e.get("gold_steps")])):
        yield n, sub, run(C, "new", "before", (1, 2)), run(C, "new", "after", (1, 2)), True, old, doc[n]
    yield "이미 쓴 두 단계 질문", C.seen(), run(C, "seen", "before", (1,)), run(C, "seen", "after", (1,)), True, old, doc["이미 쓴 두 단계 질문"]
    doc, qs = rep("cap"), C.load("questions_cap")
    for n, kinds in (("잘리는 질문", ("higher_long",)), ("부작용을 보는 새 질문", ("higher_short", "control"))):
        yield f"상한: {n}", [e for e in qs if e["kind"] in kinds], run(Cap, "new", "before", (1, 2)), run(Cap, "new", "after", (1, 2)), True, \
            ("86543cd", True, False), doc[f"{n}: before / after"]
    x, qs = json.loads((RUNS / "fair/report.json").read_text(encoding="utf-8")), [e for e in C.load("questions_fair") if e["gold_kind"]]
    b, a = ([AE.read_run(Fair.OUT / f"new_{c}.jsonl")] for c in ("before", "after"))
    total = lambda c: sum(k["n"] * k[c] for k in x["score"].values()) / len(qs)
    yield "Verifier: 채점하는 질문", qs, b, a, True, ("86543cd", True, False), (total("before"), total("after"), x["score_diff"])
    doc, qs = rep("names"), C.load("questions_names")
    b, a = ([AE.read_run(Name.OUT / f"new_{c}.jsonl")] for c in ("before", "after"))
    for n, kinds in (("LAFF와 CLIP", ("LAFF", "CLIP")), ("달라지면 안 되는 질문", ("control",))):
        yield f"이름: {n}", [e for e in qs if e["kind"] in kinds], b, a, True, ("e28e4a5", True, True), doc[n]


def summary(first: dict, second: dict, ids: list) -> dict:
    diff = [second[i] - first[i] for i in ids]
    lo, hi = AE.bootstrap(diff)
    verdict = "차이 없음" if lo <= 0 <= hi else ("높음" if lo > 0 else "낮음")
    return {"n": len(ids), "first": AE.mean([first[i] for i in ids]), "second": AE.mean([second[i] for i in ids]),
            "diff": AE.mean(diff), "ci": [lo, hi], "verdict": verdict}


def main() -> None:
    graders, out, wrong = {}, {}, []
    grader = lambda *a: graders.setdefault(a, Grade(*a))
    for name, qs, before, after, conclusion, (graph, full, same), doc in sets():
        assert all(e["id"] in r for e in qs for r in (*before, *after)), name
        qs = [e for e in qs if e["gold_kind"]]
        ways = {"A": grader(graph, full, same), "L": grader(graph, True, same), "B": grader("new", True, True)}
        per = {}
        for w, g in ways.items():
            g.use()
            per[w] = [{e["id"]: AE.mean([g(e, r[e["id"]], conclusion) for r in runs]) for e in qs} for runs in (before, after)]
        ids = [e["id"] for e in qs]
        empty = [e["id"] for e in qs if ways["L"].gold(e) and not ways["B"].gold(e)]
        base = grader("e28e4a5", True, True)  # 관계를 고치기 바로 전. 측정 뒤 이름을 고친 영향은 '앞선 이름 고침'으로 따로 셈
        changed = [e["id"] for e in qs if base.gold(e) != ways["B"].gold(e)]
        earlier = [e["id"] for e in qs if ways["L"].gold(e) != base.gold(e)]
        res = {"doc": doc, "A": summary(*per["A"], ids), "L": summary(*per["L"], ids),
               "B": summary(*per["B"], [i for i in ids if i not in empty]), "C": summary(*per["B"], [i for i in ids if i not in changed]),
               "changed_gold": changed, "earlier_gold": earlier, "empty_gold": empty,
               "cap_gold": [e["id"] for e in qs if ways["A"].gold(e) != ways["L"].gold(e)],
               "moved": {i: [[per[w][k][i] for w in "ALB"] for k in (0, 1)] for i in ids if any(per[w][k][i] != per["A"][k][i] for w in "LB" for k in (0, 1))}}
        same_as_doc = all(abs(res["A"][k] - v) < 1e-6 for k, v in zip(("first", "second", "diff"), doc))
        if not same_as_doc:
            wrong.append(name)
        res["why"] = {}
        for i in res["moved"]:  # 달라진 정답 가운데 저장된 답이 담지 못했거나(added) 담고 있던(removed) 방법
            e = next(x for x in qs if x["id"] == i)
            now, was = ways["B"].gold(e), ways["A"].gold(e)
            ways["B"].use()
            said = [set.union(*(ways["B"].cited(r[i]) for r in runs)) for runs in (before, after)]
            res["why"][i] = {"question": e["question"], "added": sorted(now - was), "removed": sorted(was - now),
                             "said_added": [sorted(s & (now - was)) for s in said], "said_removed": [sorted(s & (was - now)) for s in said]}
        res["kept"] = len({res[w]["verdict"] for w in "ALBC"}) == 1
        out[name] = res
        print(f'\n{name}{"" if same_as_doc else "  ** 문서와 다름 " + str([round(x, 3) for x in doc])}  정답이 바뀐 질문 {len(changed)}, 앞선 이름 고침 {len(earlier)}, '
              f'상한 {len(res["cap_gold"])}, 빈 정답 {empty}  {"유지" if res["kept"] else "** 결론이 달라짐"}')
        for w in "ALBC":
            x = res[w]
            print(f'  {w} n={x["n"]:3} {x["first"]:.3f} / {x["second"]:.3f} {x["diff"]:+.3f} [{x["ci"][0]:+.3f}, {x["ci"][1]:+.3f}] {x["verdict"]}')
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n문서와 다른 것:", wrong or "없음")


if __name__ == "__main__":
    main()

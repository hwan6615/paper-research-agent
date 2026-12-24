"""Router의 2차 판단을 공개 의사결정 모델로 바꾸면 나아지는지 비교합니다(지금은 qwen3.5:9b).

  python experiments/router_decision_eval.py smoke     모델마다 몇 문제와 메모리, 올리는 시간을 봅니다
  python experiments/router_decision_eval.py dev       지시문, 확신 기준, 임계값을 dev 100개로만 정합니다
  python experiments/router_decision_eval.py test      정한 설정으로 새 질문 100개를 순서를 바꿔 두 번 돌립니다(이어서 함)
  python experiments/router_decision_eval.py report    저장된 기록만 읽어 집계합니다
  smoke, dev, test 뒤에 모델 이름(9b, d1, nemotron)을 적으면 그 모델만 합니다

의사결정 모델은 글을 생성하지 않고 선택지마다 확률을 냅니다(Ollama의 /v1/systemone). 가장 높은 확률이 기준보다
낮으면 확신 낮음으로 보고, 나머지 규칙(router.decide)은 지금 Router와 같습니다.
교체 기준(미리 정함): 임베딩 + 9B(지금 방식)보다 정확도가 높고 차이의 95% 구간이 0을 넘을 때만 바꿉니다.
"""
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import llm, router, router_eval  # noqa: E402
from paper_research_agent.router import INTENTS  # noqa: E402

OUT = ROOT / "eval/runs/router_decision"
TEST = ROOT / "data/router/test_decision.txt"
MODELS = {"9b": llm.MODEL, "d1": "d1:3b", "nemotron": "nemotron-decision-b2048"}
# nemotron-3.5-decision:8b는 Ollama 0.40.23부터 돌고, 기본 배치 512토큰으로는 예시를 넣은 지시문(약 520토큰)을 읽지 못합니다.
# 그래서 같은 가중치에 배치만 키운 이름을 씁니다:
#   curl $OLLAMA_HOST/api/create -d '{"model": "nemotron-decision-b2048", "from": "nemotron-3.5-decision:8b", "parameters": {"num_batch": 2048}}'
DECISION = ("d1", "nemotron")
SEEDS = (1, 2)
BASE = "emb+9b"
CONDITIONS = ("emb", "9b", "d1", "nemotron", "emb+9b", "emb+d1", "emb+nemotron")

# 의도 정의는 LLM 분류 프롬프트 v2의 것과 같은 내용입니다.
CRITERIA = {
    "relation": "Asks how methods relate to each other, about a NAMED method: which methods or papers compare against it or build "
                "on it, or which methods it compares against, builds on or is based on.",
    "comparison": "Asks about experimental numbers (R@1, R@5, R@10) or their ranking; one method's number also counts.",
    "explanation": "Asks how a method works or what a paper does (not which other methods it is based on or compared with).",
    "out_of_scope": "Not about querying video retrieval papers at all (weather, code, other fields, translation, questions about "
                    "this system, web search requests).",
    "ambiguous": "About video retrieval papers, but the method, dataset or what is asked is missing, so no tool can be chosen "
                 "(e.g. 'Which is best?', 'Tell me about X', references to an earlier turn like 'that method')."}
PLAIN = ("The state is one Korean question sent to a system that answers questions about 33 video retrieval papers (a knowledge "
         "graph of methods, results and relations, plus a wiki of the papers). Which intent does the question have? A paper "
         "question about a method you do not know is still relation, comparison or explanation by its form.")
INSTRUCTIONS = {"plain": PLAIN,
                "shots": PLAIN + "\nExamples:\n" + "\n".join(f"Question: {q}\nIntent: {i}" for q, i in router.LLM_SHOTS)}
CUTS = [x / 100 for x in range(20, 100, 5)]


def api(path: str) -> dict:
    with urllib.request.urlopen(llm.ollama_base() + path, timeout=30) as r:
        return json.load(r)


def fresh() -> None:
    for m in api("/api/ps")["models"]:
        llm.unload(m["name"])
    for _ in range(20):
        if not api("/api/ps")["models"]:
            return
        time.sleep(1)
    raise SystemExit("모델이 내려가지 않습니다")


def ask_decision(model: str, question: str, variant: str) -> dict:
    body = {"model": MODELS[model], "state": question,
            "questions": {"intent": {"type": "choice", "instructions": INSTRUCTIONS[variant], "criteria": CRITERIA}}}
    return llm.post(llm.ollama_base() + "/v1/systemone", body, timeout=600)["answers"]["intent"]


def classify(model: str, question: str, variant: str) -> dict:
    if model == "9b":
        return router.llm_classify(question)
    a = ask_decision(model, question, variant)
    probs = a["probabilities"]
    if set(probs) != set(INTENTS):
        raise RuntimeError(f"선택지가 다릅니다: {a}")
    return {"intent": a["choice"], "prob": max(probs.values()), "probs": probs}


def collect(model: str, items: list, variant: str, path: Path) -> list:
    """질문마다 한 번씩 부르고 바로 저장합니다. 이미 있는 질문은 건너뜁니다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        done = {r["question"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    if len(done) < len(items):
        fresh()
        classify(model, "준비 질문입니다.", variant)  # 모델을 올리는 시간은 지연에 넣지 않음
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for it in items:
            if it["question"] in done:
                continue
            t0 = time.perf_counter()
            out = classify(model, it["question"], variant)
            rec = {"question": it["question"], "out": out, "seconds": round(time.perf_counter() - t0, 3)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[it["question"]] = rec
    print(path.stem, len(done), flush=True)
    return done


def embed_all(items: list) -> dict:
    cfg = json.loads((ROOT / "eval/runs/router_dev.json").read_text(encoding="utf-8"))
    pre = router_eval.precompute(router_eval.build_classifier(cfg["k"]), items, with_llm=False)
    return {p["question"]: p for p in pre}


def merge(items: list, emb: dict, got: dict, cut) -> list:
    """router_eval이 읽는 모양으로 합칩니다. 의사결정 모델은 확률이 cut 이상이면 확신 높음."""
    out = []
    for it in items:
        g = got[it["question"]]
        o = g["out"]
        conf = o["confidence"] if "confidence" in o else ("high" if o["prob"] >= cut else "low")
        out.append({**emb[it["question"]], **it, "llm": {"intent": o["intent"], "confidence": conf}, "llm_seconds": g["seconds"]})
    return out


def smoke(names) -> None:
    qs = [("CAMoE와 비교한 논문에는 어떤 것이 있어?", "relation"), ("오늘 서울 날씨 어때?", "out_of_scope"), ("비교해 줘.", "ambiguous")]
    for name in [n for n in DECISION if n in names]:
        fresh()
        t0 = time.perf_counter()
        print(name, json.dumps(ask_decision(name, qs[0][0], "plain"), ensure_ascii=False), f"올리는 시간 {time.perf_counter() - t0:.1f}s")
        for q, want in qs[1:]:
            t0 = time.perf_counter()
            a = classify(name, q, "plain")
            print("  ", want, a["intent"], round(a["prob"], 3), f"{time.perf_counter() - t0:.2f}s")
        llm.embed(["함께 올리기"])
        router.llm_classify(qs[0][0])
        print("   9B와 임베딩까지 올린 뒤:", [(m["name"], round(m["size"] / 1e9, 1), round(m["size_vram"] / 1e9, 1)) for m in api("/api/ps")["models"]], flush=True)
    fresh()
    t0 = time.perf_counter()
    router.llm_classify(qs[0][0])
    print(f"9b 올리는 시간 {time.perf_counter() - t0:.1f}s")


def dev(names) -> None:
    items = [q for q in router.load_questions() if q["split"] == "dev"]
    emb = embed_all(items)
    now = json.loads((ROOT / "eval/runs/router_dev.json").read_text(encoding="utf-8"))["settings"]
    cfg = {"emb": now["embedding"], "9b": {"variant": "v2", "cut": None, "hybrid": now["hybrid"]}, "dev": {}}  # 지금 방식은 그대로 둠
    if (OUT / "config.json").exists():
        cfg = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    got9 = merge(items, emb, collect("9b", items, "v2", OUT / "dev_9b.jsonl"), None)
    cfg["dev"]["9b"] = router_eval.evaluate(got9, "llm", ci=False)["accuracy"]
    cfg["dev"]["emb+9b"] = router_eval.evaluate(got9, "hybrid", **now["hybrid"], ci=False)["accuracy"]
    for name in [n for n in DECISION if n in names]:
        best = None
        for variant in INSTRUCTIONS:
            got = collect(name, items, variant, OUT / f"dev_{name}_{variant}.jsonl")
            for cut in CUTS:
                acc = router_eval.evaluate(merge(items, emb, got, cut), "llm", ci=False)["accuracy"]
                cfg["dev"][f"{name}/{variant}/{cut}"] = acc
                if best is None or acc > best[0]:  # 같으면 먼저 것(예시 없는 지시문, 낮은 기준)
                    best = (acc, variant, cut, got)
        acc, variant, cut, got = best
        pre = merge(items, emb, got, cut)
        s, m = router_eval.tune(pre, "hybrid")
        cfg[name] = {"variant": variant, "cut": cut, "hybrid": {"min_score": s, "min_margin": m}}
        cfg["dev"][name] = acc
        cfg["dev"][f"emb+{name}"] = router_eval.evaluate(pre, "hybrid", s, m, ci=False)["accuracy"]
    (OUT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in cfg.items() if k != "dev"}, ensure_ascii=False))
    print({k: v for k, v in cfg["dev"].items() if "/" not in k})


def test(names) -> None:
    cfg = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    items = router.load_questions(TEST)
    for name in names:
        for seed in SEEDS:
            order = list(items)
            random.Random(seed).shuffle(order)
            collect(name, order, cfg[name]["variant"], OUT / f"test_{name}_s{seed}.jsonl")
    (OUT / "test_emb.json").write_text(json.dumps(embed_all(items), ensure_ascii=False), encoding="utf-8")


def report(names) -> dict:
    cfg = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    items = router.load_questions(TEST)
    emb = json.loads((OUT / "test_emb.json").read_text(encoding="utf-8"))
    names = [n for n in names if (OUT / f"test_{n}_s{SEEDS[-1]}.jsonl").exists()]
    conditions = [c for c in CONDITIONS if c == "emb" or c.split("+")[-1] in names]
    res = {c: [] for c in conditions}
    changed = {}
    for name in names:
        gots = []
        for seed in SEEDS:
            lines = (OUT / f"test_{name}_s{seed}.jsonl").read_text(encoding="utf-8").splitlines()
            pre = merge(items, emb, {r["question"]: r for r in map(json.loads, lines)}, cfg[name]["cut"])
            gots.append(pre)
            res[name].append(router_eval.evaluate(pre, "llm"))
            res[f"emb+{name}"].append(router_eval.evaluate(pre, "hybrid", **cfg[name]["hybrid"]))
            if name == "9b":
                res["emb"].append(router_eval.evaluate(pre, "embedding", **cfg["emb"]))
        changed[name] = sum(a["llm"] != b["llm"] for a, b in zip(*gots))
    right = {}
    for c, rs in res.items():
        wrong = [{w["question"] for w in r["wrong"]} for r in rs]
        right[c] = [sum(it["question"] not in w for w in wrong) / len(wrong) for it in items]  # 두 순서의 평균
    avg = lambda v: sum(v) / len(v)
    out = {"n": len(items), "changed_by_order": changed, "conditions": {}, "diff_vs_" + BASE: {}}
    print("| 조건 | 정확도 [95% 구간] | 관계/비교/설명/범위 밖/모호 재현율 | 되묻기 | 모델 호출/질문 | 평균 지연 | 지금 방식과의 차이 [95% 구간] |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for c in conditions:
        rs, ci = res[c], router_eval.bootstrap_ci(right[c])
        d = [a - b for a, b in zip(right[c], right[BASE])]
        dci = router_eval.bootstrap_ci(d)
        rec = {i: avg([r["recall_by_intent"][i] for r in rs]) for i in INTENTS}
        out["conditions"][c] = {"accuracy": avg(right[c]), "ci95": ci, "by_order": [r["accuracy"] for r in rs], "recall": rec,
                                "ask_back": avg([r["ask_back_rate"] for r in rs]), "calls": avg([r["llm_calls_per_question"] for r in rs]),
                                "seconds": avg([r["mean_seconds"] for r in rs]), "wrong": rs[0]["wrong"]}
        out["diff_vs_" + BASE][c] = {"diff": avg(d), "ci95": dci}
        v = out["conditions"][c]
        print(f"| {c} | {v['accuracy']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {'/'.join(f'{rec[i]:.2f}' for i in INTENTS)} | {v['ask_back']:.2f} | "
              f"{v['calls']:.2f} | {v['seconds']:.2f}초 | " + ("기준 |" if c == BASE else f"{avg(d):+.2f} [{dci[0]:+.2f}, {dci[1]:+.2f}] |"))
    print("순서를 바꿨을 때 판단이 달라진 질문:", changed)
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    {"smoke": smoke, "dev": dev, "test": test, "report": report}[sys.argv[1]](sys.argv[2:] or list(MODELS))

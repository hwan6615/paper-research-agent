"""Router 평가: 정확도(질문 단위 부트스트랩 95% 구간), 혼동행렬, 되묻기 비율, 불필요한 되묻기 비율, 지연 시간.

질문마다 임베딩 분류와 LLM 분류 결과를 한 번만 모아 두고(precompute), 임계값과 조건을 바꿔 가며
모델 호출 없이 다시 계산합니다(evaluate). 같은 규칙(router.decide)을 쓰므로 실제 라우팅과 결과가 같습니다.

되묻기는 "모호"라는 출력으로 셉니다(정확도는 5개 의도 기준). 불필요한 되묻기는 정답이 모호가 아닌데 되물었고,
되묻기 전에 고른 의도(guess)는 맞았던 경우입니다. 되묻지 않아도 됐던 비율은 되묻기 중 이것의 비율입니다.

사용:
  uv run python -m paper_research_agent.router_eval dev      예시(exemplar)로 분류기를 만들고 dev에서 임계값을 정함
  uv run python -m paper_research_agent.router_eval test     dev에서 정한 설정으로 data/router/test.txt를 한 번 평가
  uv run python -m paper_research_agent.router_eval steps_dev    3-4: 조회 순서(섞인 질문) 판정을 dev에서 확인
  uv run python -m paper_research_agent.router_eval steps_test3  3-4: 같은 설정으로 새 질문 data/router/steps_test3.json을 한 번 평가
"""
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from . import llm, router
from .kbdefs import RUNS
from .router import INTENTS, EmbeddingClassifier, Router

MODES = ("embedding", "hybrid", "llm")
MIN_TEST_PER_INTENT = 8  # 평가용 질문이 의도마다 이만큼은 있어야 돌립니다(관계 12, 비교 10, 설명 8, 범위 밖 10, 모호 10 예정)


def precompute(classifier: EmbeddingClassifier, items: list, chat=llm.chat, with_llm: bool = True, prompt: str = "v2") -> list:
    """질문마다 임베딩 분류, LLM 분류 결과와 각각 걸린 시간. LLM은 모든 질문에 한 번씩 부릅니다(조건 비교용)."""
    out = []
    for n, it in enumerate(items, 1):
        began = time.perf_counter()
        emb = classifier.classify(it["question"])
        emb_s = time.perf_counter() - began
        llm_out, llm_s = None, 0.0
        if with_llm:
            began = time.perf_counter()
            llm_out = router.llm_classify(it["question"], chat, prompt)
            llm_s = time.perf_counter() - began
        out.append({**it, "emb": emb, "llm": llm_out, "emb_seconds": emb_s, "llm_seconds": llm_s})
        if n % 20 == 0:
            print(f"  {n}/{len(items)}", flush=True)
    return out


def decisions(pre: list, mode: str, min_score: float, min_margin: float) -> list:
    """질문마다 (원본 항목, Decision, 이 조건에서 걸린 시간)."""
    out = []
    for p in pre:
        emb = None if mode == "llm" else p["emb"]
        use_llm = router.needs_llm(mode, emb, min_score, min_margin)
        d = router.decide(mode, emb, p["llm"] if use_llm else None, min_score, min_margin)
        seconds = (0 if mode == "llm" else p["emb_seconds"]) + (p["llm_seconds"] if use_llm else 0)
        out.append((p, d, seconds))
    return out


def bootstrap_ci(correct: list, rounds: int = 10000, seed: int = 0) -> tuple:
    """맞음(0/1) 목록의 평균에 대한 질문 단위 부트스트랩 95% 구간."""
    rng = random.Random(seed)
    n = len(correct)
    means = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def evaluate(pre: list, mode: str, min_score: float = 0.0, min_margin: float = 0.0, ci: bool = True) -> dict:
    rows = decisions(pre, mode, min_score, min_margin)
    n = len(rows)
    correct = [int(d.intent == p["intent"]) for p, d, _ in rows]
    asked = [(p, d) for p, d, _ in rows if d.action == "ask_back"]
    routed = [(p, d) for p, d, _ in rows if d.action != "ask_back"]
    unneeded = [1 for p, d in asked if p["intent"] != "ambiguous" and d.guess == p["intent"]]
    confusion = {t: Counter() for t in INTENTS}
    for p, d, _ in rows:
        confusion[p["intent"]][d.intent] += 1
    per_intent = {t: (confusion[t][t] / sum(confusion[t].values()) if sum(confusion[t].values()) else None) for t in INTENTS}
    return {
        "mode": mode, "min_score": min_score, "min_margin": min_margin, "n": n,
        "accuracy": sum(correct) / n, "accuracy_ci95": bootstrap_ci(correct) if ci else None,
        "recall_by_intent": per_intent,
        "confusion": {t: {p: confusion[t][p] for p in INTENTS} for t in INTENTS},
        "ask_back_rate": len(asked) / n,
        "unneeded_ask_back_of_asked": (len(unneeded) / len(asked)) if asked else None,
        "unneeded_ask_back_count": len(unneeded),
        "misroute_rate_of_routed": (sum(d.intent != p["intent"] for p, d in routed) / len(routed)) if routed else None,
        "llm_calls_per_question": sum(d.llm_calls for _, d, _ in rows) / n,
        "mean_seconds": sum(s for _, _, s in rows) / n,
        "wrong": [{"question": p["question"], "true": p["intent"], "pred": d.intent, "guess": d.guess, "source": d.source}
                  for p, d, _ in rows if d.intent != p["intent"]],
    }


def grid() -> list:
    return [(round(s, 2), round(m, 2)) for s in [x / 100 for x in range(40, 96, 2)] for m in [x / 100 for x in range(0, 21)]]


def tune(pre: list, mode: str) -> tuple:
    """dev에서 (min_score, min_margin)을 고릅니다.
    embedding: 정확도(되묻기는 모호로 셈)가 가장 높은 것, 같으면 되묻기가 적은 것.
    hybrid: 정확도가 가장 높은 것에서 1%p 이내이면서 LLM 호출이 가장 적은 것(싸고 빠른 판단을 먼저 쓰려는 설계)."""
    if mode == "llm":
        return 0.0, 0.0
    scored = []
    for s, m in grid():
        r = evaluate(pre, mode, s, m, ci=False)
        scored.append((r["accuracy"], r["llm_calls_per_question"], r["ask_back_rate"], s, m))
    best = max(a for a, *_ in scored)
    if mode == "embedding":
        pick = min((x for x in scored if x[0] == best), key=lambda x: (x[2], x[3], x[4]))
    else:
        pick = min((x for x in scored if x[0] >= best - 0.01), key=lambda x: (x[1], -x[0], x[3], x[4]))
    return pick[3], pick[4]


def format_report(results: dict) -> str:
    lines = ["| 조건 | 임계값(점수/차이) | 정확도 [95% 구간] | 되묻기 비율 | 되묻지 않아도 됐던 비율 | 라우팅한 것 중 오분류 | LLM 호출/질문 | 평균 지연(초) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    pct = lambda x: "-" if x is None else f"{x:.2f}"
    for name, r in results.items():
        lo, hi = r["accuracy_ci95"]
        lines.append(f'| {name} | {r["min_score"]:.2f} / {r["min_margin"]:.2f} | {r["accuracy"]:.3f} [{lo:.3f}, {hi:.3f}] | '
                     f'{r["ask_back_rate"]:.2f} | {pct(r["unneeded_ask_back_of_asked"])} ({r["unneeded_ask_back_count"]}개) | '
                     f'{pct(r["misroute_rate_of_routed"])} | {r["llm_calls_per_question"]:.2f} | {r["mean_seconds"]:.2f} |')
    return "\n".join(lines)


def confusion_text(r: dict) -> str:
    head = "정답\\예측".ljust(14) + "".join(i[:9].rjust(10) for i in INTENTS)
    return "\n".join([head] + [t.ljust(14) + "".join(str(r["confusion"][t][p]).rjust(10) for p in INTENTS) for t in INTENTS])


def build_classifier(k: int, embed=llm.embed) -> EmbeddingClassifier:
    return EmbeddingClassifier([q for q in router.load_questions() if q["split"] == "exemplar"], embed=embed, k=k)


def run_dev(out_dir: Path = RUNS) -> dict:
    dev = [q for q in router.load_questions() if q["split"] == "dev"]
    print(f"dev {len(dev)}개, 예시 {sum(q['split'] == 'exemplar' for q in router.load_questions())}개")
    # 1) 예시당 점수에 쓸 k를 임베딩 argmax 정확도로 고름(임계값 없음)
    best_k, best_acc, cache = 1, -1, {}
    for k in (1, 3, 5):
        clf = build_classifier(k)
        pre = precompute(clf, dev, with_llm=False)
        acc = evaluate(pre, "embedding", 0.0, 0.0, ci=False)["accuracy"]
        print(f"k={k}: dev 정확도(임계값 없음) {acc:.3f}")
        cache[k] = (clf, pre, acc)
        if acc > best_acc:
            best_k, best_acc = k, acc
    clf, _, _ = cache[best_k]
    print(f"k={best_k} 선택. LLM 분류를 dev 전체에 한 번씩 돌립니다.")
    pre = precompute(clf, dev)
    settings = {m: tune(pre, m) for m in MODES}
    results = {m: evaluate(pre, m, *settings[m]) for m in MODES}
    saved = {"k": best_k, "settings": {m: {"min_score": s, "min_margin": g} for m, (s, g) in settings.items()},
             "dev": results}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "router_dev.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "router_dev_precomputed.json").write_text(json.dumps(pre, ensure_ascii=False), encoding="utf-8")
    print(format_report(results))
    for m in MODES:
        print(f"\n[{m}] 혼동행렬(dev)\n{confusion_text(results[m])}")
    return saved


def run_test(out_dir: Path = RUNS, path: Path = router.TEST) -> dict:
    """dev에서 정한 설정으로 test를 한 번 평가합니다. 임계값은 test를 보고 바꾸지 않습니다."""
    cfg = json.loads((out_dir / "router_dev.json").read_text(encoding="utf-8"))
    items = [q for q in router.load_questions(path) if q["split"] == "test"]
    short = {i: sum(q["intent"] == i for q in items) for i in INTENTS}
    if min(short.values()) < MIN_TEST_PER_INTENT:
        raise SystemExit(f"평가용 질문이 모자랍니다(의도마다 {MIN_TEST_PER_INTENT}개 이상 필요): {short}")
    clf = build_classifier(cfg["k"])
    pre = precompute(clf, items)
    results = {m: evaluate(pre, m, cfg["settings"][m]["min_score"], cfg["settings"][m]["min_margin"]) for m in MODES}
    (out_dir / "router_test.json").write_text(json.dumps({"k": cfg["k"], "n": len(items), "test": results},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "router_test_precomputed.json").write_text(json.dumps(pre, ensure_ascii=False), encoding="utf-8")
    print(format_report(results))
    for m in MODES:
        print(f"\n[{m}] 혼동행렬(test)\n{confusion_text(results[m])}")
    return results


def run_test2(out_dir: Path = RUNS) -> dict:
    """LLM 분류 프롬프트를 고친 뒤(v2) 새 평가 질문(test2)으로 v1과 v2를 같은 질문, 같은 임계값으로 비교합니다.
    임계값과 예시는 2단계 dev에서 정한 그대로입니다. test2를 보고 바꾸지 않습니다."""
    cfg = json.loads((out_dir / "router_dev.json").read_text(encoding="utf-8"))
    items = [q for q in router.load_questions(router.TEST2) if q["split"] == "test"]
    short = {i: sum(q["intent"] == i for q in items) for i in INTENTS}
    if min(short.values()) < MIN_TEST_PER_INTENT:
        raise SystemExit(f"평가용 질문이 모자랍니다(의도마다 {MIN_TEST_PER_INTENT}개 이상 필요): {short}")
    clf = build_classifier(cfg["k"])
    out = {"k": cfg["k"], "n": len(items), "by_prompt": {}}
    for prompt in ("v1", "v2"):
        pre = precompute(clf, items, prompt=prompt)
        out["by_prompt"][prompt] = {m: evaluate(pre, m, cfg["settings"][m]["min_score"], cfg["settings"][m]["min_margin"])
                                    for m in MODES}
        (out_dir / f"router_test2_{prompt}_precomputed.json").write_text(json.dumps(pre, ensure_ascii=False), encoding="utf-8")
        print(f"\n== LLM 분류 프롬프트 {prompt} ==\n{format_report(out['by_prompt'][prompt])}")
    (out_dir / "router_test2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ---------- 3-4: 조회 순서(섞인 질문) 판정 ----------

STEPS_DEV = router.ROOT / "data" / "router" / "steps_dev.json"
STEPS_TEST3 = router.ROOT / "data" / "router" / "steps_test3.json"
AGENT_DEV = router.ROOT / "data" / "agent" / "questions_34_dev.json"


def steps_dev_items() -> list:
    """dev: 새로 쓴 섞인 질문 10개 + 에이전트 dev 질문 12개 + 2단계 dev 질문 중 관계/비교/설명(한 단계)."""
    items = json.loads(STEPS_DEV.read_text(encoding="utf-8"))
    for e in json.loads(AGENT_DEV.read_text(encoding="utf-8")):
        items.append({"question": e["question"], "steps": e["intents"], "kind": "rc" if len(e["intents"]) == 2 else "intersect"})
    for q in router.load_questions():
        if q["split"] == "dev" and q["intent"] in router.STEP_INTENTS:
            items.append({"question": q["question"], "steps": [q["intent"]], "kind": "single"})
    return items


def steps_metrics(rows: list) -> dict:
    """rows: [{'kind', 'want', 'got', ...}]. got는 최종 조회 순서(route가 아니면 빈 목록)."""
    ok = [int(r["got"] == r["want"]) for r in rows]
    mixed = [r for r in rows if len(r["want"]) == 2]
    single = [r for r in rows if len(r["want"]) == 1]
    detected = [r for r in mixed if len(r["got"]) == 2]
    out = {"n": len(rows), "accuracy": sum(ok) / len(ok), "accuracy_ci95": bootstrap_ci(ok),
           "mixed_n": len(mixed), "mixed_exact": sum(r["got"] == r["want"] for r in mixed) / len(mixed) if mixed else None,
           "mixed_detected": len(detected) / len(mixed) if mixed else None,
           "order_correct_of_detected": sum(r["got"] == r["want"] for r in detected) / len(detected) if detected else None,
           "single_n": len(single), "single_exact": sum(r["got"] == r["want"] for r in single) / len(single) if single else None,
           "false_mixed": sum(len(r["got"]) == 2 for r in single) / len(single) if single else None,
           "by_kind": {k: sum(r["got"] == r["want"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)
                       for k in sorted({r["kind"] for r in rows})},
           "mean_seconds": sum(r["seconds"] for r in rows) / len(rows),
           "steps_calls_per_question": sum(r["steps_calls"] for r in rows) / len(rows)}
    return out


def run_steps(items: list, name: str, out_dir: Path = RUNS) -> dict:
    """2단계 dev에서 정한 설정(hybrid)으로 route(split=True)를 질문마다 한 번 돌립니다."""
    cfg = json.loads((out_dir / "router_dev.json").read_text(encoding="utf-8"))
    s = cfg["settings"]["hybrid"]
    r = router.build_router(s["min_score"], s["min_margin"], k=cfg["k"])
    rows = []
    for i, it in enumerate(items, 1):
        try:
            d = r.route(it["question"], "hybrid", split=True)
            rows.append({**it, "want": it["steps"], "got": d.steps, "raw": d.steps_raw, "action": d.action,
                         "guess": d.guess, "seconds": d.seconds, "steps_calls": d.steps_calls})
        except Exception as e:  # 모델 호출이 끊기면 그 질문은 틀린 것으로 기록
            rows.append({**it, "want": it["steps"], "got": [], "raw": None, "action": "error", "error": str(e)[:200],
                         "guess": "", "seconds": 0.0, "steps_calls": 0})
        if i % 10 == 0:
            print(f"{i}/{len(items)}", flush=True)
    result = {"name": name, "settings": s, "metrics": steps_metrics(rows), "rows": rows}
    (out_dir / f"router_{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    m = result["metrics"]
    lo, hi = m["accuracy_ci95"]
    print(f"\n{name}: 정확 일치 {m['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] (n={m['n']}); 섞인 질문 {m['mixed_n']}개 중 "
          f"순서까지 맞음 {m['mixed_exact']:.2f}, 섞였다고 봄 {m['mixed_detected']:.2f}; 한 단계 질문 {m['single_n']}개 중 "
          f"맞음 {m['single_exact']:.2f}, 잘못 섞였다고 봄 {m['false_mixed']:.2f}")
    print("종류별:", {k: round(v, 2) for k, v in m["by_kind"].items()})
    print(f"질문당 {m['mean_seconds']:.2f}초, 단계 판정 호출 {m['steps_calls_per_question']:.2f}회")
    for x in rows:
        if x["got"] != x["want"]:
            print(f"  틀림 [{x['kind']}] {x['question']} / 정답 {x['want']} / 결과 {x['got']} (원래 {x['raw']}, {x['action']})")
    return result


def run_steps_dev() -> dict:
    return run_steps(steps_dev_items(), "steps_dev")


def run_steps_test3() -> dict:
    return run_steps(json.loads(STEPS_TEST3.read_text(encoding="utf-8")), "steps_test3")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    {"dev": run_dev, "test": run_test, "test2": run_test2, "steps_dev": run_steps_dev,
     "steps_test3": run_steps_test3}[which]()


if __name__ == "__main__":
    main()

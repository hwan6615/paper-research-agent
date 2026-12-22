"""전체 답 평가(agent_eval 5)의 실행 기록에서 질의만 채점합니다.

    uv run python finetune/agent_plan_score.py

- 첫 질의: 처음 고른 질의(5단계의 코드 보정 포함). 최종 질의: Verifier의 재시도를 거쳐 답을 쓴 질의.
- 채점은 score.py와 같은 "질의 정확"이고, 이름은 지식 베이스의 이름 잇기(서버가 실제로 하는 것)로 잇습니다.
- 되묻기나 거절로 끝난 질문은 두 조건 모두 틀린 것으로 셉니다.
"""
import json

import linking
import score
import evalset
from paper_research_agent import agent_eval, kb_ask


def main() -> None:
    kb = kb_ask.KnowledgeBase()
    rows = evalset.load("sealed2", kb)
    plain = linking.Linker(kb, korean=False)
    result, graded = {"n": len(rows)}, {}
    for condition in ("before", "after"):
        run = agent_eval.read_run(agent_eval.RUNS / agent_eval.SUITES["5"]["runs"][condition])
        items = []
        for row in rows:
            rec = run[row["id"]]
            drafts = rec.get("drafts") or []
            ok = lambda plan: float(plan is not None and all(score.grade(row, plan, plain).values()))
            first = drafts[0]["plan"] if drafts else None
            final = drafts[-1]["plan"] if drafts else None
            verdicts = rec.get("verdicts") or []
            replan = bool(verdicts) and any(f["fix"] == "replan" for f in verdicts[0]["failures"])
            items.append({"id": row["id"], "category": f"{row['intent']}/{row['category']}", "first": ok(first),
                          "final": ok(final), "replan": replan, "rejected_right": bool(replan and ok(first)),
                          "status": rec["status"]})
        graded[condition] = items
        groups = {}
        for g in items:
            groups.setdefault(g["category"], []).append(g)
        result[condition] = {
            **{k: {"value": agent_eval.mean([g[k] for g in items]), "ci": agent_eval.bootstrap([g[k] for g in items])}
               for k in ("first", "final")},
            "replan_questions": sum(g["replan"] for g in items), "right_queries_rejected": sum(g["rejected_right"] for g in items),
            "no_draft": sum(g["status"] in ("ask_back", "rejected", "error") for g in items),
            "categories": {k: {"n": len(v), "first": agent_eval.mean([g["first"] for g in v]),
                               "final": agent_eval.mean([g["final"] for g in v])} for k, v in groups.items()}}
    result["after - before"] = {k: score.difference(graded["before"], graded["after"], k) for k in ("first", "final")}
    result["graded"] = graded
    (agent_eval.RUNS / "agent_eval5_plans.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                                            encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "graded"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

"""Verifier의 판단 모델 부분(docs/DESIGN.md): 코드로 확인할 수 없는 것을 로컬 LLM이 예/아니오로 판단합니다.

묻는 것은 셋이고 한 번의 호출로 받습니다(구조화 출력).
  query_matches   에이전트가 고른 질의(도구, 방법, 데이터셋, 지표, 방향)가 질문에 맞는가. 관계의 방향("X를 기반으로 한 방법"과
                  "X가 기반으로 한 것"), 두 방법을 함께 비교해야 하는 질문 같은 것을 봅니다.
  answers_question 답이 물은 것에 답했는가. 근거가 없어 모른다고 한 답은 이 항목을 따지지 않습니다.
  intent          질문이 어떤 종류인가(relation / comparison / explanation / other). 에이전트의 의도와 다르면 재분류합니다.

판단 모델은 지금 qwen3.5:9b입니다. 생성 대신 선택지 확률만 내는 전용 의사결정 모델로 바꾸려면 chat 인자만 바꾸면 됩니다.
판단 모델은 코드 검사를 통과한 답에만 부릅니다(코드가 이미 실패시킨 답은 어차피 다시 쓰므로).
"""
import json
from typing import Callable

from . import kb_ask, llm, verifier

INTENT_NAMES = ("relation", "comparison", "explanation")
SCHEMA = {"type": "object", "properties": {
    "query_matches": {"type": "string", "enum": ["yes", "no"]},
    "answers_question": {"type": "string", "enum": ["yes", "no"]},
    "intent": {"type": "string", "enum": [*INTENT_NAMES, "other"]}},
    "required": ["query_matches", "answers_question", "intent"]}
SYSTEM = (
    "You check one answer of a question answering system about 33 video retrieval papers. The system turned a Korean "
    "question into a knowledge base query, read the rows, and wrote the answer. Judge three things.\n"
    "1. query_matches: is the query the right one for the question? Rules for the tool: "
    "'Which methods build on X?' needs methods_built_on_method; 'What does X build on?' and 'What is X based on?' need "
    "bases_of_method; 'Which papers compare against X?' needs papers_using_method_as_baseline; 'What does X compare against?' "
    "needs baselines_of_method; a question that compares two named methods ('Which is higher, A or B?', 'How does A compare "
    "with B?') needs the tool results with both methods (method and other_method); 'Which methods are higher than X?' needs "
    "higher_than; 'Which method is the best on D?' needs best; a question about how a method works needs describe. The "
    "dataset, the metric (R@1, R@5, R@10) and the retrieval direction (text-to-video, or video-to-text for 비디오-텍스트) must "
    "be the ones asked. Answer no only if the query clearly differs from the question.\n"
    "2. answers_question: does the answer address what was asked? An answer that only says the information is missing is no.\n"
    "3. intent: what kind of question is it, whatever the query was? relation = how methods relate to each other: which "
    "methods compare against or build on a named method, or what a named method builds on, is based on or compares against; "
    "comparison = experimental numbers or their ranking (a number of one method also counts); explanation = how a method "
    "works or what a paper does; other = none of these.")


def describe_plan(plan: dict) -> str:
    tool = plan["tool"]
    lines = [f"tool: {tool} ({kb_ask.TOOLS.get(tool, '')})"]
    for key in ("method", "other_method", "dataset", "metric", "direction"):
        if plan.get(key):
            lines.append(f"{key}: {plan[key]}")
    return "\n".join(lines)


def ask_judge(question: str, plan: dict, notes: list, answer: str, chat: Callable = llm.chat) -> dict:
    body = verifier.model_body(answer)[:3000]
    shown = "\n".join(f"- {n[:300]}" for n in notes[:4]) or "(none)"
    user = (f"# Question\n{question}\n\n# Query the system used\n{describe_plan(plan)}\n\n# Notes from the knowledge base\n"
            f"{shown}\n\n# Answer\n{body}")
    return json.loads(chat(SYSTEM, user, schema=SCHEMA, num_predict=64)["text"])


def judge_failures(result: dict, agent_intent: str, answer_body: str, can_reclassify: bool = True,
                   can_replan: bool = True) -> list:
    """판단 결과를 Verifier의 실패로. 의도가 다르면 다른 항목은 의미가 없어 그것만 냅니다.
    재분류는 한 번뿐이라 이미 했으면(can_reclassify False) 의도 불일치는 무시합니다.
    고를 질의가 하나뿐인 의도(설명)는 질의를 다시 골라도 같아서(can_replan False) 질의 불일치를 쓰지 않습니다."""
    if result["intent"] in INTENT_NAMES and result["intent"] != agent_intent and can_reclassify:
        return [verifier.Failure("judge_wrong_intent", result["intent"], "reclassify")]
    out = []
    if result["query_matches"] == "no" and can_replan:
        out.append(verifier.Failure(
            "judge_query_mismatch", "A reviewer judged that the query does not match the question. Check the direction of "
            "the relation, the two methods, the dataset, the metric and the retrieval direction asked.", "replan"))
    if result["answers_question"] == "no" and not verifier.says_unknown(answer_body):
        out.append(verifier.Failure("judge_no_answer", "A reviewer judged that the answer does not address the question. "
                                    "Answer what was asked, using the given rows and wiki pages."))
    return out


# ---------- 개발용 점검: 3-2에서 저장한 답으로 판단 모델이 잘못된 질의와 의도를 알아보는지 ----------

def dev_items() -> list:
    """3-2의 세 실행에 남은 시도(질문, 질의, 답)를 중복 없이. 레이블: 질의가 정답 질의와 같은가, 질문의 정답 의도."""
    from . import agent_eval as ev
    entries = {e["id"]: e for e in ev.load_questions()}
    kb = kb_ask.KnowledgeBase()
    seen, items = set(), []
    for name in ("kb_ask", "agent_verify", "oracle_verify"):
        for rec in ev.read_run(ev.RUNS / ev.RUN_FILES[name]).values():
            e = entries[rec["id"]]
            for d in rec["drafts"]:
                key = (e["id"], json.dumps(d["plan"], sort_keys=True), d["answer"])
                if key in seen or not d["answer"]:
                    continue
                seen.add(key)
                items.append({"id": e["id"], "run": name, "question": e["question"], "intent": e["intent"], "plan": d["plan"],
                              "notes": d["notes"], "answer": d["answer"], "query_ok": ev.plan_ok(kb, d["plan"], e["gold_plan"])["args_ok"]})
    return items


def dev_report(items: list) -> dict:
    flagged = [i for i in items if i["judge"]["query_matches"] == "no"]
    bad = [i for i in items if not i["query_ok"]]
    caught = [i for i in bad if i["judge"]["query_matches"] == "no"]
    wrong_flag = [i for i in flagged if i["query_ok"]]
    right_intent = [i for i in items if i["judge"]["intent"] == i["intent"]]
    return {"n": len(items), "bad_queries": len(bad), "caught": len(caught), "flagged": len(flagged),
            "false_flags": len(wrong_flag), "intent_correct": len(right_intent),
            "intent_wrong": [(i["id"], i["run"], i["intent"], i["judge"]["intent"]) for i in items if i["judge"]["intent"] != i["intent"]],
            "missed": [(i["id"], i["run"], i["plan"]["tool"]) for i in bad if i["judge"]["query_matches"] != "no"],
            "false_flag_ids": [(i["id"], i["run"], i["plan"]["tool"]) for i in wrong_flag],
            "answers_no": sum(i["judge"]["answers_question"] == "no" for i in items)}


def main() -> None:
    import sys
    from .kbdefs import RUNS
    sys.stdout.reconfigure(encoding="utf-8")
    items = dev_items()
    for n, i in enumerate(items, 1):
        i["judge"] = ask_judge(i["question"], i["plan"], i["notes"], i["answer"])
        if n % 10 == 0:
            print(f"  {n}/{len(items)}", flush=True)
    report = dev_report(items)
    (RUNS / "judge_dev.json").write_text(json.dumps({"report": report, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

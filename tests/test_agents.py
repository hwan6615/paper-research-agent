"""3단계: 의도별 에이전트와 Verifier(코드 검사). 모델 없이 확인합니다.

- verifier의 코드 검사는 순수 함수라 입력을 만들어 직접 확인합니다.
- 그래프의 흐름(되묻기, 거절, 통과, 재시도, 질의 다시 고르기, 포기)은 진짜 MCP 서버와 지식 베이스를 쓰고
  모델 호출(llm.chat)만 가짜로 바꿔서 확인합니다.
"""
import json
import re

import pytest

from paper_research_agent import agents, kb_ask, llm, router as router_mod, verifier
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp
from paper_research_agent.verifier import check, plan_failures, salvage

pytestmark = pytest.mark.anyio

DATASETS = {"msrvtt": ["MSRVTT", "MSR-VTT"], "msrvttdidemo": ["MSRVTT->DiDeMo"], "didemo": ["DiDeMo", "DIDEMO"],
            "activitynet": ["ActivityNet"], "msvd": ["MSVD"]}


def plan(**kw):
    return {"tool": "best", "method": None, "other_method": None, "dataset": "ActivityNet", "metric": "R@1",
            "direction": "text-to-video", **kw}


# ---------- 질의가 질문과 맞는가 ----------

def kinds(failures):
    return sorted(f.kind for f in failures)


def test_plan_matches_question():
    q = "ActivityNet에서 텍스트-비디오 R@1이 가장 높은 방법은?"
    assert plan_failures("comparison", q, plan(), DATASETS) == []


def test_metric_direction_and_dataset_mismatch_are_replan():
    q = "MSVD에서 비디오-텍스트 R@5가 가장 높은 방법은?"
    fs = plan_failures("comparison", q, plan(), DATASETS)
    assert kinds(fs) == ["dataset_mismatch", "direction_mismatch", "metric_mismatch"]
    assert all(f.fix == "replan" for f in fs)
    assert plan_failures("comparison", q, plan(dataset="MSVD", metric="R@5", direction="video-to-text"), DATASETS) == []


def test_default_metric_and_direction_when_not_asked():
    q = "MSR-VTT에서 가장 높은 방법은?"
    assert plan_failures("comparison", q, plan(dataset="MSR-VTT"), DATASETS) == []
    assert kinds(plan_failures("comparison", q, plan(dataset="MSR-VTT", metric="R@5"), DATASETS)) == ["metric_mismatch"]


def test_longer_dataset_name_hides_the_shorter_one():
    q = "MSRVTT->DiDeMo 설정에서 R@1이 가장 높은 방법은?"
    assert verifier.datasets_in(q, DATASETS) == {"msrvttdidemo"}


def test_method_must_appear_in_question_and_be_present_when_needed():
    q = "X-Pool과 비교한 논문은?"
    assert plan_failures("relation", q, plan(tool="papers_using_method_as_baseline", method="X-Pool", dataset=None), DATASETS) == []
    assert kinds(plan_failures("relation", q, plan(tool="x", method="CLIP4Clip", dataset=None), DATASETS)) == ["method_not_in_question"]
    assert kinds(plan_failures("relation", q, plan(tool="x", method=None, dataset=None), DATASETS)) == ["method_missing"]
    # higher_than은 기준 방법이 있어야 함
    assert kinds(plan_failures("comparison", "MSVD에서 R@1이 더 높은 방법은?", plan(tool="higher_than", dataset="MSVD"),
                               DATASETS)) == ["method_missing"]


# ---------- 답이 근거와 맞는가 ----------

ROWS = [{"method": "CLIP4Clip", "paper": "2104.08860", "dataset": "MSRVTT", "split": "1k-A", "setting": "",
         "direction": "text-to-video", "R@1": 44.5, "R@5": 71.4, "R@10": 81.6, "evidence": "2104.08860 Table 2"}]
MATERIAL = {"1": json.dumps(ROWS[0])}
CITATIONS = {"cited": 1, "unknown_ids": [], "uncited_items": 0, "rows_given": 1, "pages_given": 0, "unsupported": []}


def answer_check(answer, intent="comparison", citations=None, material=None, rows=None, question="MSR-VTT R@1은?", p=None):
    return check(intent, question, p or plan(dataset="MSR-VTT"), rows or ROWS, [], answer, citations or CITATIONS,
                 material or MATERIAL, DATASETS)


def test_good_answer_passes():
    assert answer_check("CLIP4Clip의 R@1은 44.5입니다 [1].").passed


def test_number_not_in_material_fails():
    v = answer_check("CLIP4Clip의 R@1은 45.7입니다 [1].")
    assert [f.kind for f in v.failures] == ["number_not_in_material"] and "45.7" in v.failures[0].detail


def test_hanja_and_garbled_fail_but_not_when_the_question_has_hanja():
    assert [f.kind for f in answer_check("CLIP4Clip은 検索 성능이 44.5입니다 [1].").failures] == ["hanja"]
    assert answer_check("CLIP4Clip은 検索 성능이 44.5입니다 [1].", question="MSR-VTT 検索 R@1은?").passed
    assert "garbled" in [f.kind for f in answer_check("정답 정답 정답 정답 정답 정답 정답 정답 정답 정답 44.5 [1]").failures]


def test_citation_problems():
    bad = {**CITATIONS, "cited": 0, "uncited_items": 0}
    assert [f.kind for f in answer_check("44.5입니다.", citations=bad).failures] == ["no_citation"]
    bad = {**CITATIONS, "uncited_items": 2}
    assert [f.kind for f in answer_check("- CLIP4Clip 44.5 [1]\n- 다른 것", citations=bad).failures] == ["uncited_items"]
    bad = {**CITATIONS, "unknown_ids": ["9"]}
    assert [f.kind for f in answer_check("44.5 [1] [9]", citations=bad).failures] == ["unknown_id"]


def test_unsupported_items_from_the_existing_check_become_failures():
    cit = {**CITATIONS, "unsupported": [{"item": "- X: 12.0 [1]", "cited": ["1"], "numbers": [12.0], "name": "X"}]}
    v = answer_check("CLIP4Clip 44.5 [1]", citations=cit)
    assert [f.kind for f in v.failures] == ["unsupported"] and "12" in v.failures[0].detail


def test_answering_without_material_fails_unless_it_says_unknown():
    empty = {**CITATIONS, "rows_given": 0, "cited": 0}
    assert [f.kind for f in answer_check("CLIP4Clip이 가장 높습니다.", citations=empty, rows=[], material={}).failures] \
        == ["answered_without_material"]
    assert answer_check("지식 베이스에 없어서 알 수 없습니다.", citations=empty, rows=[], material={}).passed
    assert answer_check("I do not know.", citations=empty, rows=[], material={}).passed


def test_relation_names_must_be_in_rows():
    rel = [{"relation": "X-Pool compared with TeachText", "method": "X-Pool", "paper": "2203.15086"}]
    mat = {"1": json.dumps(rel[0])}
    cit = {**CITATIONS, "list_items": 2}
    ok = answer_check("- X-Pool [1]", "relation", cit, mat, rel, "TeachText와 비교한 논문은?",
                      plan(tool="papers_using_method_as_baseline", method="TeachText", dataset=None))
    assert ok.passed
    bad = answer_check("- X-Pool [1]\n- Cap4Video [1]", "relation", cit, mat, rel, "TeachText와 비교한 논문은?",
                       plan(tool="papers_using_method_as_baseline", method="TeachText", dataset=None))
    assert [f.kind for f in bad.failures] == ["name_not_in_rows"] and "Cap4Video" in bad.failures[0].detail


def test_explanation_needs_a_wiki_citation_and_known_names():
    wiki = {"W1": "## [W1] wiki page of 2301.00184\nCap4Video uses captions generated by GPT-2 for retrieval."}
    cit = {"cited": 1, "unknown_ids": [], "uncited_items": 0, "rows_given": 0, "pages_given": 1, "unsupported": []}
    p = plan(tool="describe", method="Cap4Video", dataset=None)
    q = "Cap4Video는 보조 캡션을 어디에 쓰나요?"
    assert check("explanation", q, p, [], [], "Cap4Video는 캡션을 검색에 씁니다 [W1].", cit, wiki, DATASETS).passed
    no_cite = check("explanation", q, p, [], [], "Cap4Video는 캡션을 검색에 씁니다.", cit, wiki, DATASETS)
    assert [f.kind for f in no_cite.failures] == ["wiki_not_cited"]
    other = check("explanation", q, p, [], [], "Cap4Video는 CLIP4Clip과 비슷합니다 [W1].", cit, wiki, DATASETS)
    assert [f.kind for f in other.failures] == ["name_not_in_wiki"] and "CLIP4Clip" in other.failures[0].detail


def test_feedback_text_lists_failures_by_kind():
    v = verifier.Verdict([verifier.Failure("a", "one", "rewrite"), verifier.Failure("b", "two", "replan")])
    assert v.feedback() == "- one\n- two" and v.feedback("replan") == "- two" and v.needs_replan and not v.passed


def test_salvage_keeps_only_verified_items():
    rows = [{"method": "A", "R@1": 10.5, "evidence": "e"}, {"method": "B", "R@1": 20.5, "evidence": "e"}]
    material = {"1": json.dumps(rows[0]), "2": json.dumps(rows[1])}
    answer = "- A: R@1 10.5 [1]\n- B: R@1 99.9 [2]\n- C: 아무 근거 없음"
    text, (kept, dropped) = salvage(answer, "q", rows, [], "R@1", rows, {}, material)
    assert (kept, dropped) == (1, 2)
    assert "A: R@1 10.5 [1]" in text and "99.9" not in text and "C:" not in text
    assert text.startswith(verifier.SALVAGE_NOTICE) and "[1] A" in text.split("Sources")[1]
    nothing, counts = salvage("- C: 아무 근거 없음", "q", rows, [], "R@1", rows, {}, material)
    assert nothing == verifier.SALVAGE_NOTHING and counts == (0, 1)


def test_model_body_cuts_code_added_blocks():
    a = "본문 [1]\n\nReference values of the asked method (added by code):\n- x 1.0\n\nSources\n[1] s"
    assert verifier.model_body(a) == "본문 [1]\n\nReference values of the asked method (added by code):\n- x 1.0".split("\n\nReference")[0]


# ---------- 그래프의 흐름 ----------

class FakeRouter:
    def __init__(self, intent, action="route", steps=None):
        self.decision = router_mod.Decision(intent=intent, action=action, source="embedding", guess=intent,
                                            message="안내" if action != "route" else None, steps=steps or [])
        self.splits = []

    def route(self, question, mode="hybrid", split=False):
        self.splits.append(split)
        return self.decision


class FakeModel:
    """plan 호출과 답 쓰기 호출을 구분해 차례로 준비한 출력을 냅니다."""

    def __init__(self, plans, answers, judges=()):
        self.plans, self.answers, self.judges = list(plans), list(answers), list(judges)
        self.calls = []

    def __call__(self, system, user, *, schema=None, num_predict=1024, num_ctx=0, think=False):
        props = schema["properties"] if schema else {}
        kind = "plan" if "tool" in props else "judge" if "query_matches" in props else "answer"
        self.calls.append((kind, user))
        queue = {"plan": self.plans, "answer": self.answers, "judge": self.judges}[kind]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return {"text": json.dumps({"answer": item} if kind == "answer" else item)}

    def of(self, kind):
        return [u for k, u in self.calls if k == kind]


REL_PLAN = {"tool": "papers_using_method_as_baseline", "method": "TeachText", "other_method": None, "dataset": None,
            "metric": "R@1", "direction": "text-to-video"}
Q_REL = "TeachText와 비교한 논문은 어떤 것들이야?"


async def run_agent(monkeypatch, model, intent, question, **kw):
    kw.setdefault("ask_less", False)  # 되묻기 전에 다시 보는 길은 test_topic.py에서 봅니다
    monkeypatch.setattr(llm, "chat", model)
    async with KBClient(mcp) as client:
        agent = agents.Agent(client, await client.datasets(),
                             FakeRouter(intent, kw.pop("action", "route"), kw.pop("steps", None)), **kw)
        return await agent.ask(question)


async def first_row_method():
    async with KBClient(mcp) as client:
        rows, _, _ = await client.run_plan(REL_PLAN)
    return rows[0]["method"]


async def test_ask_back_and_reject_do_not_touch_the_tools(monkeypatch):
    model = FakeModel([REL_PLAN], ["x"])
    for action, status in (("ask_back", "ask_back"), ("reject", "rejected")):
        out = await run_agent(monkeypatch, model, "ambiguous", "성능이 제일 좋은 방법이 뭐야?", action=action)
        assert out["status"] == status and out["answer"] == "안내" and model.calls == []


async def test_good_answer_passes_on_the_first_try(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "answered" and out["attempts"] == 0 and out["verdicts"][-1]["passed"]
    assert [t["node"] for t in out["trace"]] == ["route", "plan", "query", "write", "verify"]
    assert "Sources" in out["answer"] and len(model.of("plan")) == 1 and len(model.of("answer")) == 1


async def test_plan_only_offers_the_tools_of_the_intent(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"])
    await run_agent(monkeypatch, model, "relation", Q_REL)
    listing = model.of("plan")[0].split("# Datasets")[0]
    assert "papers_using_method_as_baseline" in listing and "higher_than" not in listing and "describe" not in listing


async def test_bad_answer_is_rewritten_with_the_failure_in_the_prompt(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]\n- 존재하지않는방법Zzz [1]", f"- {method} [1]"])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "answered" and out["attempts"] == 1
    second = model.of("answer")[1]
    assert "# Your previous answer" in second and "Zzz" in second and "name_not" not in second
    assert "not in any relation row" in second
    assert len(model.of("plan")) == 1  # 질의는 다시 고르지 않음
    assert [t["node"] for t in out["trace"]].count("write") == 2


async def test_mismatched_plan_is_chosen_again_with_the_problem_in_the_prompt(monkeypatch):
    q = "ActivityNet에서 텍스트-비디오 R@5가 가장 높은 방법은?"
    wrong = {**REL_PLAN, "tool": "best", "method": None, "dataset": "ActivityNet", "metric": "R@1"}
    right = {**wrong, "metric": "R@5"}
    async with KBClient(mcp) as client:
        rows, _, _ = await client.run_plan(right)
    answer = f"- {rows[0]['method']}: R@5 {rows[0]['R@5']:g} [1]"
    model = FakeModel([wrong, right], [answer])
    out = await run_agent(monkeypatch, model, "comparison", q)
    assert out["status"] == "answered" and out["attempts"] == 1 and out["plan"]["metric"] == "R@5"
    assert "# Problems found in your previous query" in model.of("plan")[1] and "R@5" in model.of("plan")[1]
    assert "# Problems found" not in model.of("plan")[0]


async def test_retry_budget_ends_with_verified_items_only(monkeypatch):
    method = await first_row_method()
    bad = f"- {method} [1]\n- 존재하지않는방법Zzz [1]"
    model = FakeModel([REL_PLAN], [bad])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "partial" and out["attempts"] == agents.MAX_RETRIES
    assert out["kept_items"] == 1 and out["dropped_items"] == 1
    assert "Zzz" not in out["answer"] and out["answer"].startswith(verifier.SALVAGE_NOTICE)
    assert len(model.of("answer")) == 1 + agents.MAX_RETRIES


async def test_nothing_verified_means_unknown(monkeypatch):
    model = FakeModel([REL_PLAN], ["- 존재하지않는방법Zzz [1]"])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "unknown" and out["answer"] == verifier.SALVAGE_NOTHING


async def test_without_the_verifier_the_first_answer_goes_out(monkeypatch):
    model = FakeModel([REL_PLAN], ["- 존재하지않는방법Zzz [1]"])
    out = await run_agent(monkeypatch, model, "relation", Q_REL, verify=False)
    assert out["status"] == "answered" and out["attempts"] == 0 and len(model.of("answer")) == 1
    assert "Zzz" in out["answer"]


async def test_explanation_agent_reads_the_wiki(monkeypatch):
    p = {**REL_PLAN, "tool": "describe", "method": "Cap4Video"}
    model = FakeModel([p], ["Cap4Video는 보조 캡션을 검색에 씁니다 [W1]."])
    out = await run_agent(monkeypatch, model, "explanation", "Cap4Video는 보조 캡션을 어디에 쓰나요?")
    assert out["intent"] == "explanation" and out["plan"]["tool"] == "describe"
    assert "wiki page of" in out["answer"]


async def test_generation_error_is_a_failure_and_the_retry_prompt_has_no_previous_answer(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [RuntimeError("Ollama 500: token repeat limit reached"), f"- {method} [1]"])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "answered" and out["attempts"] == 1
    assert out["drafts"][0]["error"].startswith("RuntimeError") and out["drafts"][0]["answer"] == ""
    assert out["verdicts"][0]["failures"][0]["kind"] == "generation_error"
    second = model.of("answer")[1]
    assert "# Your previous answer" not in second and "failed to produce an answer" in second


async def test_generation_error_every_time_ends_unknown(monkeypatch):
    model = FakeModel([REL_PLAN], [RuntimeError("boom")])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "unknown" and out["attempts"] == agents.MAX_RETRIES and out["answer"] == verifier.SALVAGE_NOTHING


# ---------- 판단 모델과 재분류 ----------

OK = {"query_matches": "yes", "answers_question": "yes", "intent": None}


def ok(intent):
    return {**OK, "intent": intent}


async def rows_of(plan_dict):
    async with KBClient(mcp) as client:
        return (await client.run_plan(plan_dict))[0]


def test_says_unknown_needs_no_citation():
    assert verifier.says_unknown("제공된 지식 베이스에는 정보가 없습니다.")
    assert verifier.says_unknown("I do not know.")
    assert not verifier.says_unknown("X는 Y와 비교했지만 Z에 대한 정보는 없습니다 [1].")
    assert not verifier.says_unknown("CLIP4Clip의 R@1은 44.5입니다 [1].")


async def test_judge_sees_a_different_intent_and_the_question_goes_to_that_agent(monkeypatch):
    q = "DiffusionRet은 무엇을 기반으로 만들어졌어?"
    explain = {**REL_PLAN, "tool": "describe", "method": "DiffusionRet"}
    relate = {**REL_PLAN, "tool": "bases_of_method", "method": "DiffusionRet"}
    rows = await rows_of(relate)
    model = FakeModel([explain, relate], ["DiffusionRet은 확산 모델을 씁니다 [W1].", "\n".join(f"- {r['method']} [{n}]" for n, r in enumerate(rows, 1))],
                      [ok("relation"), ok("relation")])
    out = await run_agent(monkeypatch, model, "explanation", q, judge=True)
    assert out["status"] == "answered" and out["intent"] == "relation" and out["reclassified"] and out["attempts"] == 0
    assert [t["node"] for t in out["trace"]].count("reclassify") == 1
    assert out["decision"]["intent"] == "explanation"
    assert len(model.of("plan")) == 2 and len(model.of("judge")) == 2


async def test_reclassify_happens_once(monkeypatch):
    explain = {**REL_PLAN, "tool": "describe", "method": "DiffusionRet"}
    relate = {**REL_PLAN, "tool": "bases_of_method", "method": "DiffusionRet"}
    rows = await rows_of(relate)
    answer = "\n".join(f"- {r['method']} [{n}]" for n, r in enumerate(rows, 1))
    # 판단 모델이 계속 다른 의도라고 해도 두 번째부터는 무시하고 통과시킨다
    model = FakeModel([explain, relate], ["DiffusionRet은 확산 모델을 씁니다 [W1].", answer], [ok("relation"), ok("explanation")])
    out = await run_agent(monkeypatch, model, "explanation", "DiffusionRet은 무엇을 기반으로 만들어졌어?", judge=True)
    assert out["status"] == "answered" and out["intent"] == "relation" and len(model.of("judge")) == 2


async def test_judge_query_mismatch_makes_the_agent_choose_the_query_again(monkeypatch):
    monkeypatch.setattr(kb_ask, "SAME_NAME", False)  # 거꾸로 고른 질의가 빈 결과를 내는 상황
    q = "CLIP을 기반으로 한 방법들은 뭐가 있어?"
    reversed_plan = {**REL_PLAN, "tool": "bases_of_method", "method": "CLIP"}
    right = {**REL_PLAN, "tool": "methods_built_on_method", "method": "CLIP"}
    rows = await rows_of(right)
    good = "\n".join(f"- {r['method']} [{n}]" for n, r in enumerate(rows, 1))
    model = FakeModel([reversed_plan, right], ["제공된 지식 베이스에는 정보가 없습니다.", good],
                      [{**ok("relation"), "query_matches": "no", "answers_question": "no"}, ok("relation")])
    out = await run_agent(monkeypatch, model, "relation", q, judge=True)
    assert out["status"] == "answered" and out["attempts"] == 1 and out["plan"]["tool"] == "methods_built_on_method"
    assert "A reviewer judged that the query does not match" in model.of("plan")[1]
    assert out["verdicts"][0]["failures"][0]["kind"] == "judge_query_mismatch"  # 모른다는 답은 answers_question을 따지지 않음
    assert [f["kind"] for f in out["verdicts"][0]["failures"]] == ["judge_query_mismatch"]


async def test_judge_says_the_answer_misses_the_point_so_it_is_rewritten(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"], [{**ok("relation"), "answers_question": "no"}, ok("relation")])
    out = await run_agent(monkeypatch, model, "relation", Q_REL, judge=True)
    assert out["status"] == "answered" and out["attempts"] == 1 and len(model.of("answer")) == 2
    assert "does not address the question" in model.of("answer")[1]


async def test_judge_is_called_only_after_the_code_check_passes(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]\n- 존재하지않는방법Zzz [1]", f"- {method} [1]"], [ok("relation")])
    out = await run_agent(monkeypatch, model, "relation", Q_REL, judge=True)
    assert out["status"] == "answered" and out["attempts"] == 1
    assert len(model.of("judge")) == 1  # 첫 답은 코드 검사에서 떨어져 판단 모델을 부르지 않음
    assert out["verdicts"][0]["judge"] is None and out["verdicts"][1]["judge"]["intent"] == "relation"


async def test_a_failing_judge_call_falls_back_to_the_code_check(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"], [RuntimeError("boom")])
    out = await run_agent(monkeypatch, model, "relation", Q_REL, judge=True)
    assert out["status"] == "answered" and out["attempts"] == 0 and "error" in out["verdicts"][0]["judge"]


async def test_without_the_judge_flag_no_judge_call(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"], [ok("comparison")])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert out["status"] == "answered" and model.of("judge") == []


async def test_explanation_has_one_query_so_the_judge_query_mismatch_is_not_used(monkeypatch):
    plan = {**REL_PLAN, "tool": "describe", "method": "DiffusionRet"}
    model = FakeModel([plan], ["DiffusionRet은 확산 모델로 검색을 푼다 [W1]."], [{**ok("explanation"), "query_matches": "no"}])
    out = await run_agent(monkeypatch, model, "explanation", "DiffusionRet은 검색을 어떻게 풀어?", judge=True)
    assert out["status"] == "answered" and out["attempts"] == 0 and len(model.of("plan")) == 1


def test_judge_failures_ignore_the_mismatch_when_the_query_cannot_change():
    from paper_research_agent import judge
    r = {"query_matches": "no", "answers_question": "yes", "intent": "explanation"}
    assert [f.kind for f in judge.judge_failures(r, "explanation", "답", can_replan=False)] == []
    assert [f.kind for f in judge.judge_failures(r, "relation", "답", can_reclassify=False)] == ["judge_query_mismatch"]


# ---------- 질의 선택 안내와 두 방법 비교 규칙 ----------

Q_TWO = "CAMoE와 CLIP4Clip 중에 MSVD 텍스트-비디오 R@1이 더 높은 건 어느 쪽이야?"
TWO = {"tool": "higher_than", "method": "CAMoE", "other_method": "CLIP4Clip", "dataset": "MSVD", "metric": "R@1",
       "direction": "text-to-video"}


def test_normalize_plan_sends_a_two_method_comparison_to_results():
    plan, changed = agents.normalize_plan("comparison", Q_TWO, TWO)
    assert changed and plan["tool"] == "results" and plan["other_method"] == "CLIP4Clip"
    # 한 방법만 있거나 다른 의도, 또는 이름이 질문에 없으면 그대로
    assert agents.normalize_plan("comparison", Q_TWO, {**TWO, "other_method": None}) == ({**TWO, "other_method": None}, False)
    assert agents.normalize_plan("relation", Q_TWO, TWO)[1] is False
    assert agents.normalize_plan("comparison", Q_TWO, {**TWO, "other_method": "ZetaNet"})[1] is False
    assert agents.normalize_plan("comparison", Q_TWO, {**TWO, "tool": "results"})[1] is False


async def test_the_agent_runs_results_when_the_model_picks_higher_than_for_two_methods(monkeypatch):
    model = FakeModel([TWO], ["CAMoE와 CLIP4Clip의 MSVD R@1을 비교한 결과를 확인했습니다 [1]."])
    out = await run_agent(monkeypatch, model, "comparison", Q_TWO)
    assert out["plan"]["tool"] == "results" and any(t.get("normalized") for t in out["trace"] if t["node"] == "plan")
    assert "Never use it when the question names two methods" in model.of("plan")[0]


async def test_hints_off_keeps_the_old_query_choice(monkeypatch):
    model = FakeModel([TWO], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "comparison", Q_TWO, hints=False)
    assert out["plan"]["tool"] == "higher_than" and "Never use it" not in model.of("plan")[0]


def test_router_prompt_versions_differ_only_in_the_based_on_direction():
    from paper_research_agent import router
    v1, v2 = router.PROMPTS["v1"], router.PROMPTS["v2"]
    assert "is based on" not in v1[0] and "is based on" in v2[0]
    assert len(v2[1]) == len(v1[1]) + 1 and ("ClipBERT는 무엇을 바탕으로 만들어졌어?", "relation") in v2[1]


# ---------- 3-4: 섞인 질문(앞 조회의 결과를 뒤 조회가 씀) ----------

from paper_research_agent import multistep, names  # noqa: E402


@pytest.fixture(scope="module")
def kb34():
    return kb_ask.KnowledgeBase()


def chain_plan(tool, method=None, dataset=None, metric="R@1", other=None):
    return {"tool": tool, "method": method, "other_method": other, "dataset": dataset, "metric": metric,
            "direction": "text-to-video"}


Q_TOP = "CLIP4Clip과 비교한 방법 중 MSVD 텍스트-비디오 R@5가 가장 높은 건 어느 거야?"
STEPS_TOP = [{"tool": "papers_using_method_as_baseline", "method": "CLIP4Clip"},
             {"op": "top", "dataset": "msvd", "metric": "R@5", "direction": "text-to-video"}]


async def test_relation_then_comparison_ranks_only_the_methods_the_first_lookup_found(monkeypatch, kb34):
    model = FakeModel([chain_plan("papers_using_method_as_baseline", "CLIP4Clip"),
                       chain_plan("best", None, "MSVD", "R@5")], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "relation", Q_TOP, steps=["relation", "comparison"], chain=True, verify=False)
    pool = {multistep.key_of(r) for r in multistep.relation_rows(kb34, STEPS_TOP[0])}
    assert [t["node"] for t in out["trace"]] == ["route", "lookup", "plan", "query", "write", "verify"]
    assert out["intent"] == "comparison" and out["chain"]["first"] == "relation" and len(out["chain"]["found"]) == len(pool)
    assert out["plan"]["tool"] == "best" and {names.key(m) for m in out["plan"]["among"]} == pool
    keys = {multistep.key_of(r) for r in out["drafts"][0]["given"]}
    assert keys and keys <= pool
    top = max(out["drafts"][0]["given"], key=lambda r: r["R@5"])
    assert {multistep.key_of(top)} == multistep.gold(kb34, STEPS_TOP)["keys"]
    first_prompt, second_prompt = model.of("plan")
    assert "papers_using_method_as_baseline" in first_prompt.split("# Datasets")[0]
    listing = second_prompt.split("# Datasets")[0]  # 둘째 질의는 후보를 받는 질의만 고름
    assert "best" in listing and "higher_than" in listing and "papers_using_method_as_baseline" not in listing


async def test_relation_then_higher_than_keeps_the_reference_rows_and_only_candidates(monkeypatch, kb34):
    q = "CLIP4Clip을 기반으로 한 방법 중 DiDeMo에서 CLIP4Clip보다 R@1이 높은 방법은?"
    steps = [{"tool": "methods_built_on_method", "method": "CLIP4Clip"},
             {"op": "higher_than", "method": "CLIP4Clip", "dataset": "didemo", "metric": "R@1", "direction": "text-to-video"}]
    model = FakeModel([chain_plan("methods_built_on_method", "CLIP4Clip"),
                       chain_plan("higher_than", "CLIP4Clip", "DiDeMo")], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "relation", q, steps=["relation", "comparison"], chain=True, verify=False)
    rows = out["drafts"][0]["given"]
    shown = {multistep.key_of(r) for r in rows if r.get("role") != multistep.REFERENCE}
    assert shown == multistep.gold(kb34, steps)["keys"] and any(r.get("role") == multistep.REFERENCE for r in rows)


async def test_comparison_then_relation_asks_the_relation_of_the_top_method(monkeypatch, kb34):
    q = "ActivityNet R@1 1위 방법이 무엇을 기반으로 만들어졌는지 알려줘."
    best, _, _ = kb_ask.run(kb34, chain_plan("best", None, "ActivityNet"))
    want = agents.entity_name(best[0]["method"])
    model = FakeModel([chain_plan("best", None, "ActivityNet"), chain_plan("bases_of_method", "아무 방법")], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "comparison", q, steps=["comparison", "relation"], chain=True, verify=False)
    assert out["intent"] == "relation" and out["chain"]["found"] == [want]
    assert out["plan"]["tool"] == "bases_of_method" and out["plan"].get("among") is None
    rows = out["drafts"][0]["given"]
    assert rows and all(want in r["relation"] for r in rows)  # 모델이 정한 방법 대신 첫 조회가 고른 방법으로 조회함


async def test_two_methods_in_one_relation_question_keep_only_the_shared_methods(monkeypatch, kb34):
    q = "CLIP4Clip과 X-CLIP을 둘 다 비교한 논문은 어떤 게 있어?"
    steps = [{"tool": "papers_using_method_as_baseline", "method": "CLIP4Clip"},
             {"tool": "papers_using_method_as_baseline", "method": "X-CLIP"}]
    model = FakeModel([chain_plan("papers_using_method_as_baseline", "CLIP4Clip", other="X-CLIP")], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "relation", q, steps=["relation"], chain=True, verify=False)
    assert {multistep.key_of(r) for r in out["drafts"][0]["given"]} == multistep.gold(kb34, steps)["keys"]
    assert "both CLIP4Clip and X-CLIP" in " ".join(out["drafts"][0]["notes"])
    assert "BOTH X and Y" in model.of("plan")[0]


async def test_a_first_lookup_with_no_methods_leaves_no_candidates(monkeypatch):
    model = FakeModel([chain_plan("papers_using_method_as_baseline", "없는방법Zz"), chain_plan("best", None, "MSVD")], ["모릅니다."])
    out = await run_agent(monkeypatch, model, "relation", "없는방법Zz와 비교한 논문 중 MSVD R@1 1위는?",
                          steps=["relation", "comparison"], chain=True, verify=False)
    assert out["plan"]["among"] == [] and out["drafts"][0]["given"] == []
    assert any("no candidates" in n for n in out["drafts"][0]["notes"])


async def test_without_the_chain_flag_a_mixed_decision_is_run_as_one_lookup(monkeypatch):
    model = FakeModel([chain_plan("best", None, "MSVD")], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "comparison", Q_TOP, steps=["relation", "comparison"], verify=False)
    assert [t["node"] for t in out["trace"]][:3] == ["route", "plan", "query"] and out["chain"] is None
    assert "among" not in out["plan"] and len(model.of("plan")) == 1


def test_repair_relation_plan_swaps_a_dataset_name_out_of_the_method_field():
    ds = {"didemo": ["DiDeMo"], "msvd": ["MSVD"]}
    bad = chain_plan("papers_using_method_as_baseline", "DiDeMo", other="MDMMT")
    fixed, changed = agents.repair_relation_plan(bad, ds)
    assert changed and fixed["method"] == "MDMMT" and fixed["other_method"] is None
    ok = chain_plan("papers_using_method_as_baseline", "MDMMT", other="X-CLIP")  # 두 방법이면 그대로
    assert agents.repair_relation_plan(ok, ds) == (ok, False)
    assert agents.repair_relation_plan(chain_plan("papers_using_method_as_baseline", "DiDeMo"), ds)[1] is False


async def test_the_second_plan_gets_a_note_and_drops_names_that_are_not_candidates(monkeypatch):
    # 모델이 둘째 질의에 질문의 방법(CLIP4Clip)을 other_method로 넣고 method에 데이터셋을 넣어도, 후보를 좁힌 best는 그 칸을 비움
    messy = chain_plan("best", "MSVD", "MSVD", "R@5", other="CLIP4Clip")
    model = FakeModel([chain_plan("papers_using_method_as_baseline", "CLIP4Clip"), messy], ["답 [1]."])
    out = await run_agent(monkeypatch, model, "relation", Q_TOP, steps=["relation", "comparison"], chain=True, verify=False)
    assert out["plan"]["tool"] == "best" and out["plan"]["method"] is None and out["plan"]["other_method"] is None
    assert not any(t.get("normalized") for t in out["trace"] if t["node"] == "plan")  # 두 방법 비교 규칙을 쓰지 않음
    first, second = model.of("plan")
    assert "Plan only the FIRST lookup" in first and "already found by an earlier lookup" in second
    assert "# Lookup note" in model.of("answer")[0] and "candidate methods" in model.of("answer")[0]


async def test_a_relation_question_about_two_methods_tells_the_writer_the_rows_are_already_filtered(monkeypatch):
    model = FakeModel([chain_plan("papers_using_method_as_baseline", "CLIP4Clip", other="X-CLIP")], ["답 [1]."])
    await run_agent(monkeypatch, model, "relation", "CLIP4Clip과 X-CLIP을 둘 다 비교한 논문은?", steps=["relation"], chain=True,
                    verify=False)
    assert "BOTH CLIP4Clip and X-CLIP" in model.of("answer")[0]


# 3-4b: chain 설명(best/higher_than)은 후보가 있는 둘째 질의에만 씁니다. 한 단계 질문에 쓰면 results 질문이 best로 갔습니다.
def test_chain_hints_for_best_apply_only_to_narrowed_second_step():
    single = agents.tool_set("comparison", True, chain=False)
    plain = agents.tool_set("comparison", True, chain=True)
    narrowed = agents.tool_set("comparison", True, chain=True, narrowed=True)
    assert plain == single  # 한 단계 질문의 질의 선택은 chain 여부와 상관없음
    assert set(narrowed) == {"best", "higher_than"}
    assert narrowed["best"] == agents.CHAIN_HINTS["best"] and plain["best"] != agents.CHAIN_HINTS["best"]


def test_chain_keeps_both_rule_for_relation_and_legacy_switch(monkeypatch):
    rel = agents.tool_set("relation", True, chain=True)
    assert rel["papers_using_method_as_baseline"] == agents.CHAIN_HINTS["papers_using_method_as_baseline"]
    monkeypatch.setattr(agents, "LEGACY_CHAIN_HINTS", True)
    legacy = agents.tool_set("comparison", True, chain=True)
    assert legacy["best"] == agents.CHAIN_HINTS["best"] and legacy["higher_than"] == agents.CHAIN_HINTS["higher_than"]


# ---------- 4단계: 피드백 메모리의 교훈을 프롬프트에 넣기 ----------

from paper_research_agent import memory as memory_mod  # noqa: E402


def lesson_memory():
    mem = memory_mod.Memory(":memory:")
    base = {"tool": "papers_using_method_as_baseline", "method": "X", "other_method": None, "dataset": None,
            "metric": "R@1", "direction": "text-to-video"}
    nc = {"kind": "no_citation", "detail": "d", "fix": "rewrite"}
    for i in (1, 2):
        mem.add_record({"id": f"q{i}", "decision": {"intent": "relation"},
                        "verdicts": [{"passed": False, "failures": [nc]}, {"passed": True, "failures": []}],
                        "drafts": [{"plan": base}, {"plan": base}]}, f"관계 질문 {i}")
    wrong = {**base, "method": "Zzz"}
    mf = {"kind": "method_not_in_question", "detail": "The method Zzz does not appear in the question.", "fix": "replan"}
    mem.add_record({"id": "q3", "decision": {"intent": "relation"},
                    "verdicts": [{"passed": False, "failures": [mf]}, {"passed": True, "failures": []}],
                    "drafts": [{"plan": wrong}, {"plan": base}]}, "TeachText와 비교한 논문")
    return mem


def test_plan_prompt_is_unchanged_without_memory_and_has_a_lessons_block_with_it(monkeypatch):
    seen = []

    def chat(system, user, **kw):
        seen.append(user)
        return {"text": json.dumps(REL_PLAN)}
    monkeypatch.setattr(llm, "chat", chat)
    kb = type("K", (), {"kb": {"datasets": DATASETS}})()
    kb_ask.plan(kb, Q_REL)
    kb_ask.plan(kb, Q_REL, memory="")
    kb_ask.plan(kb, Q_REL, feedback="f", memory="- lesson one")
    assert seen[0] == seen[1] and "Lessons" not in seen[0]
    assert "# Lessons from earlier mistakes on similar questions\n- lesson one" in seen[2]
    assert seen[2].index("# Lessons") < seen[2].index("# Problems found in your previous query")


async def test_agent_without_lessons_keeps_prompts_and_trace_as_before(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"])
    out = await run_agent(monkeypatch, model, "relation", Q_REL)
    assert all("Lessons" not in u for _, u in model.calls)
    assert all("memory" not in t for t in out["trace"])


async def test_agent_with_lessons_puts_them_in_the_plan_and_answer_prompts(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"])
    with lesson_memory() as mem:
        lessons = memory_mod.Lessons(mem, "retrieve", lambda texts: [[1.0, 0.0] for _ in texts], k_plan=2, min_count=2)
        out = await run_agent(monkeypatch, model, "relation", Q_REL, lessons=lessons)
    plan_prompt, answer_prompt = model.of("plan")[0], model.of("answer")[0]
    assert "# Lessons from earlier mistakes on similar questions" in plan_prompt
    assert "Correct query fields for it: method = X" in plan_prompt and "Zzz" not in plan_prompt  # 틀린 값은 보여 주지 않음
    assert "# Lessons from earlier mistakes\n- " + memory_mod.WRITE_RULES["no_citation"] in answer_prompt
    spans = {t["node"]: t for t in out["trace"]}
    assert spans["plan"]["memory"][0].startswith("row:") and spans["write"]["memory"] == ["rule:no_citation"]
    assert out["status"] == "answered"


async def test_static_lessons_do_not_need_the_store_to_match(monkeypatch):
    method = await first_row_method()
    model = FakeModel([REL_PLAN], [f"- {method} [1]"])
    with memory_mod.Memory(":memory:") as mem:  # 빈 저장소
        out = await run_agent(monkeypatch, model, "relation", Q_REL, lessons=memory_mod.Lessons(mem, "static"))
    assert memory_mod.PLAN_RULES["direction_mismatch"] in model.of("plan")[0]
    assert memory_mod.WRITE_RULES["unsupported"] in model.of("answer")[0] and out["status"] == "answered"


# ---------- 지식 베이스에 없는 지표 ----------

async def catalog_of():
    async with KBClient(mcp) as client:
        return agents.reading.Catalog(await client.methods(), await client.datasets())


async def test_a_missing_metric_is_answered_by_code_without_a_lookup(monkeypatch):
    model = FakeModel([], [])
    for steps in (["comparison"], ["relation", "comparison"]):
        out = await run_agent(monkeypatch, model, "comparison", "DiDeMo에서 CLIP4Clip보다 R@2이 높은 방법은?",
                              catalog=await catalog_of(), chain=True, steps=steps)
        assert out["status"] == "no_metric" and "R@2 기준으로는 답할 수 없습니다" in out["answer"]
        assert model.calls == [] and out["drafts"] == []


async def test_missing_metric_rule_leaves_other_questions_alone(monkeypatch):
    method = await first_row_method()
    for question, kw in ((Q_REL + " MdR", {"catalog": await catalog_of()}), (Q_REL, {})):
        out = await run_agent(monkeypatch, FakeModel([REL_PLAN], [f"- {method} [1]"]), "relation", question, **kw)
        assert out["status"] == "answered" and "참고: 비교에 쓰는" not in out["answer"]


async def test_a_known_metric_is_answered_with_a_note_about_the_missing_one():
    async with KBClient(mcp) as client:
        agent = agents.Agent(client, await client.datasets(), None, catalog=await catalog_of())
    s = {"question": "MSVD에서 X-Pool의 R@1과 Rsum은?", "decision": {"action": "route", "intent": "comparison", "steps": []}}
    note = agent.with_metric_note(s, "답")
    assert note.startswith("참고: 비교에 쓰는 결과 표에는") and "Rsum" in note and note.endswith("\n\n답")


async def test_a_rank_metric_answer_says_lower_is_better_and_how_many_papers_report_it(monkeypatch):
    plan = {"tool": "best", "method": None, "other_method": None, "dataset": "MSVD", "metric": "R@1", "direction": "text-to-video"}
    model = FakeModel([plan], ["가장 낮은 방법은 다음과 같습니다 [1]"])
    out = await run_agent(monkeypatch, model, "comparison", "MSVD에서 MnR이 가장 낮은 방법은?", catalog=await catalog_of())
    assert out["plan"]["metric"] == "MnR" and "낮을수록 좋습니다" in out["answer"]
    assert re.search(r"논문 \d+편 중 \d+편만 MnR 값이", out["answer"])


def test_entities_of_a_rank_metric_are_the_lowest():
    rows = [{"method": "A", "MdR": 3.0}, {"method": "B", "MdR": 1.0}, {"method": "C", "MdR": 1.0}]
    assert agents.pick_entities({"tool": "best", "metric": "MdR"}, rows) == ["B", "C"]


@pytest.mark.parametrize("question, action", [("Flickr30K에서 MnR이 가장 낮은 방법은?", "route"),
                                              ("VATEX에서 QB-Norm의 평균 순위 값은?", "reject")])
async def test_no_rank_value_is_answered_by_code(monkeypatch, question, action):
    """값이 없으면 모델이 답을 쓰지 않습니다. 범위 밖으로 간 질문도 지표와 이름이 있으면 비교로 보냅니다."""
    named = "QB-Norm" in question
    plan = {"tool": "results" if named else "best", "method": "QB-Norm" if named else None, "other_method": None,
            "dataset": "VATEX" if named else "Flickr30K", "metric": "R@1", "direction": "text-to-video"}
    model = FakeModel([plan], ["쓰면 안 됨"])
    out = await run_agent(monkeypatch, model, "comparison", question, action=action, catalog=await catalog_of())
    assert out["status"] == "no_value" and "MnR 값이 없어" in out["answer"] and out["drafts"] == []
    assert model.of("answer") == []


async def test_rank_words_do_not_reroute_other_questions(monkeypatch):
    for question in ("MnR이 무슨 뜻이야?", "프로야구 평균 순위 1위 팀은?", "MSVD에서 제일 좋은 방법은?"):
        out = await run_agent(monkeypatch, FakeModel([], []), "ambiguous", question, action="ask_back", catalog=await catalog_of())
        assert out["status"] == "ask_back"

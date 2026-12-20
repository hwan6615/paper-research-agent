"""1단계: MCP 도구 서버. 완료 기준은 MCP를 거쳐도 0단계와 같은 답이 나오는 것입니다.

모델 없이 확인하는 것:
  - 도구가 kb_ask.run과 같은 행(키 순서까지), 논문, 메모를 낸다(19개 질문의 plan, 기존 plan과 0단계 실행의 plan 둘 다)
  - 직접 호출과 MCP 경로가 모델에 보내는 프롬프트가 글자 하나까지 같다(그러면 같은 모델 출력은 같은 답이 된다)
모델이 필요한 것(-m ollama): 실제로 19개를 MCP로 답하게 해 0단계 서명과 비교
"""
import json
import sys

import pytest
from mcp import Client, StdioServerParameters

from paper_research_agent import kb_ask, kbdefs, llm, mcp_client, repro
from paper_research_agent.mcp_server import mcp

pytestmark = pytest.mark.anyio
NEEDS_RAW = pytest.mark.skipif(not (kbdefs.PARSED / "2301.00184.md").exists(), reason="raw/parsed 없음(README의 원문 준비)")


def plans() -> list:
    """(질문 id, plan): 기존 판정 답의 plan(옛 형식)과 0단계 실행 1의 plan(other_method 포함)."""
    old = repro.baseline()
    new = {r["id"]: r for r in repro.read_jsonl(kbdefs.ROOT / "eval/runs/repro_run1.jsonl")}
    return [(f"{q['id']}/{tag}", src[q["id"]]["plan"]) for q in repro.questions()
            for tag, src in (("old", old), ("run1", new))]


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


async def test_five_tools_with_schemas():
    async with Client(mcp) as c:
        tools = (await c.list_tools()).tools
        assert sorted(t.name for t in tools) == ["check_table_row", "compare_methods", "find_relations",
                                                 "rank_results", "read_wiki"]
        assert all(t.output_schema for t in tools)
        assert all(t.description for t in tools)
        assert json.loads((await c.read_resource("kb://datasets")).contents[0].text) == kb_ask.KnowledgeBase().kb["datasets"]


async def test_tools_return_the_same_rows_as_kb_ask_run(kb):
    different = []
    async with mcp_client.KBClient(mcp) as client:
        for qid, p in plans():
            want_rows, want_papers, want_notes = kb_ask.run(kb, p)
            rows, papers, notes = await client.run_plan(p)
            # 행의 키 순서까지 같아야 같은 프롬프트가 만들어집니다
            if (json.dumps(rows, ensure_ascii=False) != json.dumps(want_rows, ensure_ascii=False)
                    or papers != want_papers or notes != want_notes):
                different.append(qid)
    assert not different, different


async def test_same_prompts_as_direct_call(kb, monkeypatch):
    """직접 호출(kb_ask.ask)과 MCP 경로(mcp_client.ask)가 모델에 보내는 두 프롬프트가 같다."""
    seen = []

    def fake_chat(system, user, *, schema=None, num_predict=1024, num_ctx=0, think=False):
        seen.append((system, user))
        text = json.dumps(PLAN) if schema and "tool" in schema["properties"] else json.dumps({"answer": "x [1]"})
        return {"text": text}

    monkeypatch.setattr(llm, "chat", fake_chat)
    bad = []
    async with mcp_client.KBClient(mcp) as client:
        for qid, plan in plans():
            PLAN = plan
            question = next(q["question"] for q in repro.questions() if q["id"] == qid.split("/")[0])
            seen.clear()
            kb_ask.ask(kb, question)
            direct = list(seen)
            seen.clear()
            await mcp_client.ask(client, question)
            if seen != direct:
                bad.append(qid)
    assert not bad, bad


async def test_stdio_transport_end_to_end():
    """서버를 별도 프로세스로 띄워 stdio로 호출한다(실제 배포 형태)."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "paper_research_agent.mcp_server"])
    async with Client(params) as c:
        r = await c.call_tool("find_relations", {"method": "TeachText", "relation": "compared_with", "direction": "incoming"})
        assert not r.is_error and len(r.structured_content["rows"]) == 8


@NEEDS_RAW
async def test_check_table_row_finds_value_in_source_table():
    async with Client(mcp) as c:
        ok = (await c.call_tool("check_table_row", {"paper_id": "2301.00184", "method": "X-Pool", "value": 46.9})).structured_content
        assert ok["found"] and ok["rows"][0]["match"] == "exact" and "46.9" in ok["rows"][0]["row"]
        wrong = (await c.call_tool("check_table_row", {"paper_id": "2301.00184", "method": "X-Pool", "value": 99.9})).structured_content
        assert not wrong["found"] and wrong["rows"]  # 행은 있으나 수치가 없다
        only_t1 = (await c.call_tool("check_table_row", {"paper_id": "2301.00184", "method": "X-Pool", "table": "Table 2"})).structured_content
        assert {r["table"] for r in only_t1["rows"]} == {"2"}


async def test_check_table_row_errors_are_explicit():
    async with Client(mcp) as c:
        r = await c.call_tool("check_table_row", {"paper_id": "not-an-id", "method": "X"})
        assert r.is_error and "arXiv id" in r.content[0].text
        r = await c.call_tool("check_table_row", {"paper_id": "9999.99999", "method": "X"})
        assert r.is_error and "원문이 없습니다" in r.content[0].text


async def test_read_wiki():
    async with Client(mcp) as c:
        by_paper = (await c.call_tool("read_wiki", {"paper_id": "2301.00184"})).structured_content
        assert by_paper["found"] and not by_paper["truncated"] and "Linked pages" not in by_paper["text"]
        by_method = (await c.call_tool("read_wiki", {"method": "Cap4Video"})).structured_content
        assert by_method["paper"] == "2301.00184" and by_method["text"] == by_paper["text"]
        assert not (await c.call_tool("read_wiki", {"paper_id": "9999.99999"})).structured_content["found"]
        assert not (await c.call_tool("read_wiki", {"paper_id": "../kb/kb"})).structured_content["found"]  # 경로 탈출 차단


@pytest.mark.ollama
async def test_live_answers_via_mcp_equal_step0_golden():
    """1단계 완료 기준: MCP를 거쳐도 질문 19개의 근거 번호, 수치, 근거 내용이 0단계와 같다."""
    golden = json.loads((kbdefs.ROOT / "tests/golden/signatures_step0.json").read_text(encoding="utf-8"))["answers"]
    bad = {}
    async with mcp_client.KBClient(mcp) as client:
        for q in repro.questions():
            out = await mcp_client.ask(client, q["question"])
            d = repro.diff(golden[q["id"]]["signature"], repro.signature({"answer": out["answer"], "citations": out["citations"]}))
            if d:
                bad[q["id"]] = d
    assert not bad, json.dumps(bad, ensure_ascii=False)[:2000]

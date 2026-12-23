"""7단계 화면. 모델 없이 확인합니다: 저장된 기록을 화면 자료로 바꾸기, 서버의 요청 검사, 단계별 진행 표시."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from paper_research_agent import agents, kb_ask, llm, ui
from paper_research_agent.kbdefs import ROOT, RUNS
from test_agents import FakeModel, FakeRouter, Q_REL, REL_PLAN, first_row_method, run_agent

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


def saved(name, questions):
    asked = {q["id"]: q["question"] for q in json.loads((ROOT / "data/agent" / questions).read_text(encoding="utf-8"))}
    return {r["id"]: {**r, "question": asked[r["id"]]} for r in ui.read_records(RUNS / name)}


# ---------- 기록을 화면 자료로 ----------

def test_split_answer_separates_what_the_code_added():
    parts = ui.split_answer("- A: 1 [1]\n\nCheck (added by code): these items ...:\n- B: numbers 2 not in [1]\n\n"
                            "Reference values of the asked method (added by code; ...):\n- C: R@1 3\n\n"
                            "Sources\n[1] A: 2104.08860 Table 1\n[W1] wiki page of 2104.08860")
    assert parts == {"body": "- A: 1 [1]", "check": ["B: numbers 2 not in [1]"], "reference": ["C: R@1 3"],
                     "sources": {"1": "A: 2104.08860 Table 1", "W1": "wiki page of 2104.08860"}}


def test_table_refs():
    assert ui.refs_of("X: 2106.11097 Table 1 (written as A); 2106.11097 Table 1; 2106.11097 Table 3") == [
        {"paper": "2106.11097", "table": "1"}, {"paper": "2106.11097", "table": "3"}]
    assert ui.refs_of('X builds on CLIP: 2203.15086 sentence: "We bootstrap"') == []


@pytest.mark.parametrize("run, questions", [("agent_eval5_after.jsonl", "questions_5.json"),
                                            ("agent_eval5b_after.jsonl", "questions_5b.json")])
def test_every_saved_record_can_be_shown(kb, run, questions):
    for r in saved(run, questions).values():
        v = ui.view(kb, r)
        json.dumps(v)
        assert len(v["steps"]) == len(r["trace"]) and len(v["attempts"]) == len(r["verdicts"])
        assert set(v["answer"]["sources"]) <= set(v["every"])  # 답의 근거는 모두 눌러 볼 수 있음
        assert all(v["every"][i] == s for i, s in v["answer"]["sources"].items())
        for a, verdict in zip(v["attempts"], r["verdicts"]):   # 화면이 판정을 바꾸지 않음
            assert a["passed"] == verdict["passed"] and len(a["failures"]) == len(verdict["failures"])


def test_retry_shows_the_reason_and_what_changed(kb):
    v = ui.view(kb, saved("agent_eval5b_after.jsonl", "questions_5b.json")["h11"])
    first, second = v["attempts"]
    assert v["status_label"] == "검증 통과 (재시도 1번)" and not first["passed"] and second["passed"]
    assert {f["label"] for f in first["failures"]} == {"인용한 근거와 맞지 않는 항목", "근거에 없는 수치"}
    assert any(x["mark"] == "gone" for x in first["lines"])
    assert len(v["calls"]) == 1  # 답만 다시 썼으므로 질의는 한 번


def test_chained_question_shows_both_lookups(kb):
    v = ui.view(kb, saved("agent_eval5b_after.jsonl", "questions_5b.json")["m17"])
    assert [c["tool"] for c in v["calls"]] == ["find_relations", "rank_results"]
    assert v["calls"][1]["args"]["among"] == f'앞 조회가 찾은 {len(v["calls"][0]["found"])}개'
    assert v["steps"][0]["detail"].startswith("관계 다음 비교") and "<svg" in v["graph"]


def test_labels_cover_every_failure_kind():
    import re
    used = set()
    for name in ("verifier.py", "judge.py", "agents.py"):
        used |= set(re.findall(r'Failure\("([a-z_]+)"', (ROOT / "src/paper_research_agent" / name).read_text(encoding="utf-8")))
    assert used and used <= set(ui.FAILURES)


def test_missing_paper_text_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "PARSED", tmp_path)
    assert ui.table_of("2104.08860", "1") == {"caption": "", "rows": [], "missing": True}


# ---------- 단계 알림 ----------

async def test_steps_are_reported_and_the_result_is_the_same(monkeypatch):
    method = await first_row_method()
    answers = [f"- {method} [1]\n- 존재하지않는방법Zzz [1]", f"- {method} [1]"]
    plain = await run_agent(monkeypatch, FakeModel([REL_PLAN], list(answers)), "relation", Q_REL)
    seen, ask = [], agents.Agent.ask
    monkeypatch.setattr(agents.Agent, "ask", lambda self, q: ask(self, q, on_step=seen.append))
    out = await run_agent(monkeypatch, FakeModel([REL_PLAN], list(answers)), "relation", Q_REL)
    assert seen == out["trace"]
    assert [t["node"] for t in seen] == ["route", "plan", "query", "write", "verify", "write", "verify"]
    same = ("status", "answer", "attempts", "plan", "drafts", "verdicts", "citations", "llm_calls")
    assert {k: out[k] for k in same} == {k: plain[k] for k in same}


async def test_a_step_is_reported_before_the_next_model_call_starts(monkeypatch):
    """모델 호출이 이벤트 루프를 막아도 앞 단계는 이미 화면에 가 있어야 합니다."""
    method = await first_row_method()
    model, seen, before = FakeModel([REL_PLAN], [f"- {method} [1]"]), [], []

    def chat(*args, **kw):
        before.append([t["node"] for t in seen])
        return model(*args, **kw)
    ask = agents.Agent.ask
    monkeypatch.setattr(agents.Agent, "ask", lambda self, q: ask(self, q, on_step=seen.append))
    await run_agent(monkeypatch, chat, "relation", Q_REL)
    assert before == [["route"], ["route", "plan", "query"]]


# ---------- 서버 ----------

@pytest.fixture
def serve():
    servers = []

    def start(records=(), live=None):
        server = ui.Server(0, list(records), live)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def get(url, body=None, **headers):
    request = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


JSON = {"Content-Type": "application/json"}


def test_replay_server_shows_records_and_refuses_questions(serve):
    base = serve([saved("agent_eval5b_after.jsonl", "questions_5b.json")["h11"]])
    state = json.loads(get(base + "/state")[1])
    assert state["live"] is False and state["records"][0]["attempts"] == 1
    assert json.loads(get(base + "/record?number=0")[1])["status"] == "answered"
    assert "<html" in get(base + "/")[1]
    assert get(base + "/ask", {"question": "안녕"}, **JSON)[0] == 404
    for bad in ("/record?number=1", "/record?number=-1", "/table?paper=../../x&number=1", "/wiki?paper=..%2f..%2fkb", "/nope"):
        assert get(base + bad)[0] == 404


def test_requests_from_other_sites_are_refused(serve):
    base = serve(live=object())
    assert get(base + "/state", Host="evil.example")[0] == 403
    assert get(base + "/ask", {"question": "x"}, **{"Content-Type": "text/plain"})[0] == 403
    assert get(base + "/ask", {"question": " "}, **JSON)[0] == 400
    assert get(base + "/ask", {"question": "가" * (ui.MAX_QUESTION + 1)}, **JSON)[0] == 400


async def test_live_question_streams_steps_then_the_answer_and_recovers_from_errors(serve, monkeypatch, tmp_path):
    method = await first_row_method()
    monkeypatch.setattr(llm, "chat", FakeModel([REL_PLAN], [f"- {method} [1]"]))
    tries = []

    async def make_agent(client):
        tries.append(1)
        if len(tries) == 1:
            raise urllib.error.URLError("refused")
        return agents.Agent(client, await client.datasets(), FakeRouter("relation"))
    live = ui.Live(make_agent, tmp_path / "log.jsonl")
    live.start()
    base = serve(live=live)

    def ask():
        return [json.loads(x) for x in get(base + "/ask", {"question": Q_REL}, **JSON)[1].splitlines()]
    failed = ask()
    assert [e["type"] for e in failed] == ["error"] and "Ollama" in failed[0]["value"]
    events = ask()
    assert [e["type"] for e in events] == ["step"] * 5 + ["done"]
    assert [e["value"]["label"] for e in events[:-1]] == ["의도 판정", "질의 고르기", "조회", "답 쓰기", "검증"]
    assert events[-1]["value"]["status_label"] == "검증 통과" and method in events[-1]["value"]["answer"]["body"]
    logged = ui.read_records(tmp_path / "log.jsonl")
    assert len(logged) == 1 and "material" not in logged[0]["drafts"][0]


def test_shipped_examples_cover_every_ending(kb):
    records = ui.read_records(ui.EXAMPLES)
    assert {r["status"] for r in records} >= {"answered", "partial", "ask_back", "rejected"}
    assert any(r["attempts"] and r["status"] == "answered" for r in records) and any(r["chain"] for r in records)
    for r in records:
        json.dumps(ui.view(kb, r))

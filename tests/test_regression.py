"""0단계 회귀 테스트: ontology-llm-wiki의 판정 질문 19개 kb 답과 옮긴 코드를 비교합니다.

- 결정적(오프라인) 테스트: 기존 답의 plan으로 kb_ask.run을 돌립니다. 모델 호출이 없어 항상 같아야 합니다.
    1. 원본 HEAD(1906a95) 코드가 지금 그래프로 낸 행과 완전히 같다(이식이 질의 코드를 바꾸지 않았다)
    2. 기존 답의 근거와 달라지는 질문은 known_drift.json에 원인과 함께 적힌 것뿐이다
- 저장된 실행 결과(eval/runs/repro_run1.jsonl)를 기존 답과 비교하는 테스트도 오프라인입니다.
- 실제 Ollama로 19개를 다시 묻는 테스트는 pytest -m ollama 로만 돕니다.
"""
import json
from pathlib import Path

import pytest

from paper_research_agent import kb_ask, repro

GOLDEN = Path(__file__).parent / "golden"
KNOWN = json.loads((GOLDEN / "known_drift.json").read_text(encoding="utf-8"))
DRIFT = KNOWN["drift"]  # 기존 plan으로 run()을 돌려도 근거가 달라지는 질문
NOW = {**DRIFT, **KNOWN["after_corrections"]}  # 그래프의 결과를 고친 뒤(kb/corrections.json)의 지금 상태
LIVE_DRIFT = {**DRIFT, **KNOWN["live_only"]}  # 모델이 plan을 새로 만드는 실행에서 달라지는 질문
RUNS = Path(repro.ROOT) / "eval" / "runs"


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


@pytest.fixture(autouse=True)
def original_lookup(monkeypatch):
    """이식이 원본과 같은지 보는 테스트라, 2026-12-25에 고친 조회 상한은 끄고 돌립니다."""
    monkeypatch.setattr(kb_ask, "FULL_LISTS", False)


def test_full_lists_change_only_two_questions(kb, monkeypatch):
    """조회 상한을 고친 뒤 행이 달라지는 질문: m14는 잘리던 방법 2개가 더 나오고, m22는 겹치는 기준 행만 줄어든다."""
    methods = lambda rows: {r["method"] for r in rows}
    changed, olds = {}, repro.baseline()
    for q in repro.questions():
        old = kb_ask.run(kb, olds[q["id"]]["plan"])[0]
        with monkeypatch.context() as m:
            m.setattr(kb_ask, "FULL_LISTS", True)
            new = kb_ask.run(kb, olds[q["id"]]["plan"])[0]
        if new != old:
            changed[q["id"]] = (len(old), len(new), len(methods(new) - methods(old)))
            assert methods(old) <= methods(new)
    assert changed == {"m14": (15, 17, 2), "m22": (10, 6, 0)}


def test_there_are_19_questions():
    qs = repro.questions()
    assert len(qs) == 19
    assert len({q["id"] for q in qs}) == 19
    assert set(repro.baseline()) == {q["id"] for q in qs}


def test_rows_equal_original_head_output(kb):
    """같은 plan이면 원본 HEAD 코드와 행, 위키 대상 논문, 메모가 완전히 같다."""
    golden = json.loads((GOLDEN / "rows_original_1906a95.json").read_text(encoding="utf-8"))
    olds = repro.baseline()
    for q in repro.questions():
        rows, papers, notes = kb_ask.run(kb, olds[q["id"]]["plan"])
        got = json.loads(json.dumps({"rows": rows, "papers": papers, "notes": notes}))
        want = {k: golden[q["id"]][k] for k in ("rows", "papers", "notes")}
        assert got == want, q["id"]


def test_rows_differ_from_baseline_only_where_known(kb):
    """기존 답의 근거와 달라지는 질문은 known_drift.json에 적힌 것과 정확히 같다(새로 깨지지도, 몰래 고쳐지지도 않음)."""
    differing = {r["id"] for r in repro.rows_check(kb) if not r["match"]}
    assert differing == set(NOW), (sorted(differing - set(NOW)), sorted(set(NOW) - differing))


def test_signature_ignores_wording():
    a = {"answer": "* A 61.2 [1]\n* B [W1]\n\nSources\n[1] x\n[W1] y", "citations": {"sources": {"1": "x", "W1": "y"}}}
    b = {"answer": "- B [W1]\n- A scored 61.2 [1]\n\nSources\n[1] x\n[W1] y", "citations": {"sources": {"1": "x", "W1": "y"}}}
    assert repro.signature(a) == repro.signature(b)
    c = {"answer": "* A 61.3 [1]\n\nSources\n[1] x", "citations": {"sources": {"1": "x"}}}
    assert repro.diff(repro.signature(a), repro.signature(c))["numbers"] == {"only_old": [61.2], "only_new": [61.3]}


@pytest.mark.parametrize("name", ["repro_run1.jsonl", "repro_run2.jsonl"])
def test_saved_runs_match_baseline_except_known_drift(name):
    path = RUNS / name
    if not path.exists():
        pytest.skip(f"{name} 없음: uv run python -m paper_research_agent.repro run --out eval/runs/{name}")
    results = repro.compare(repro.read_jsonl(path))
    differing = {r["id"] for r in results if not r["match"]}
    unexpected = sorted(differing - set(LIVE_DRIFT))
    assert not unexpected, f"known_drift에 없는 질문이 기존 답과 다릅니다: {unexpected}"
    assert differing == set(LIVE_DRIFT), f"기록된 차이가 사라졌습니다: {sorted(set(LIVE_DRIFT) - differing)}"


@pytest.mark.ollama
def test_live_answers_match_baseline_except_known_drift(tmp_path):
    out = tmp_path / "live.jsonl"
    repro.run(out)
    results = repro.compare(repro.read_jsonl(out))
    unexpected = [r for r in results if not r["match"] and r["id"] not in LIVE_DRIFT]
    assert not unexpected, repro.report(unexpected)


# ---------- 1단계 이후의 기준: 0단계 시점의 이 레포 답 ----------

STEP0 = json.loads((GOLDEN / "signatures_step0.json").read_text(encoding="utf-8"))["answers"]


def _against_step0(records: list) -> list:
    """질문마다 0단계 기준 서명과 다른 점. 같으면 빈 dict."""
    by_id = {r["id"]: r for r in records}
    return [(i, repro.diff(want["signature"], repro.signature(by_id[i]) if by_id.get(i, {}).get("answer") else
                           {"ids": [], "numbers": [], "sources": {}})) for i, want in STEP0.items()]


@pytest.mark.parametrize("name", ["repro_run1.jsonl", "repro_run2.jsonl"])
def test_saved_runs_equal_step0_golden(name):
    path = RUNS / name
    if not path.exists():
        pytest.skip(f"{name} 없음")
    bad = {i: d for i, d in _against_step0(repro.read_jsonl(path)) if d}
    assert not bad, bad


@pytest.mark.ollama
def test_live_answers_equal_step0_golden(tmp_path):
    """1단계 이후(MCP, Router 등)에 지켜야 할 기준: 근거 번호, 수치, 근거 내용이 0단계와 같다."""
    out = tmp_path / "live.jsonl"
    repro.run(out)
    bad = {i: d for i, d in _against_step0(repro.read_jsonl(out)) if d}
    assert not bad, json.dumps(bad, ensure_ascii=False)[:2000]

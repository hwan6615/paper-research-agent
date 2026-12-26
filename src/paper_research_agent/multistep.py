"""3-4: 여러 단계로 푸는 질문의 정답 계산.

질문 항목의 gold_steps가 단계 목록입니다. 첫 단계는 관계 질의(tool)이고, 그 결과 방법 집합 S를 만듭니다.
마지막 단계가 S에 하는 일(op)로 질문 종류가 갈립니다.
  top          S의 방법 중 데이터셋의 지표값이 가장 높은 방법(들)
  higher_than  S의 방법 중 method(기준 방법)보다 같은 분할에서 높은 방법(kb_ask.higher_than과 같은 규칙)
  list         S의 방법 중 그 데이터셋에 지표값이 있는 방법
  (관계 질의가 하나 더 오면) 두 관계 집합의 교집합
정답은 사람이 정한 단계를 지식 베이스에 실행해 코드가 계산합니다. 모델의 답은 쓰지 않습니다.
"""
from . import kb_ask, names
from .kbdefs import RANK_METRICS

REFERENCE = "the asked method (reference)"
OPS = ("top", "higher_than", "list")


def plan_of(step: dict) -> dict:
    """단계를 kb_ask.run이 받는 질의로 바꿉니다(빠진 값은 기본값)."""
    return {"tool": step["tool"], "method": step.get("method"), "other_method": step.get("other_method"),
            "dataset": step.get("dataset"), "metric": step.get("metric", "R@1"),
            "direction": step.get("direction", "text-to-video")}


def key_of(row: dict) -> str:
    return names.key(row["method"])


def relation_rows(kb: kb_ask.KnowledgeBase, step: dict) -> list:
    rows, _, _ = kb_ask.run(kb, plan_of(step))
    return [r for r in rows if r.get("role") != REFERENCE]


def result_rows(kb: kb_ask.KnowledgeBase, step: dict) -> list:
    """데이터셋과 방향의 결과 행(지표값이 있는 것), 높은 순."""
    dataset, metric = kb.dataset(step["dataset"]), step.get("metric", "R@1")
    rows = kb.results(None, dataset, step.get("direction", "text-to-video"), ranks=metric in RANK_METRICS)
    return sorted((r for r in rows if r.get(metric) is not None), key=lambda r: -kb_ask.score(r, metric))


def gold(kb: kb_ask.KnowledgeBase, steps: list) -> dict:
    """{'keys': 정답 방법 키 집합, 'rows': 정답 행, 'pool': 첫 단계가 만든 방법 키 집합}."""
    first, last = steps[0], steps[-1]
    pool = {key_of(r) for r in relation_rows(kb, first)}
    if "tool" in last:  # 관계 질의가 하나 더: 교집합
        other = relation_rows(kb, last)
        rows = [r for r in other if key_of(r) in pool]
        return {"keys": {key_of(r) for r in rows}, "rows": rows, "pool": pool}
    op, metric = last["op"], last.get("metric", "R@1")
    rows = result_rows(kb, last)
    if op == "higher_than":
        own = [kb.kb["methods"][kb.reported_by(kb.method(last["method"]))]["paper"]]
        rows = [r for r in kb_ask.higher_than(rows, own, metric, []) if r.get("role") != REFERENCE]
    rows = [r for r in rows if key_of(r) in pool]
    if op == "top" and rows:
        best = max(kb_ask.score(r, metric) for r in rows)
        rows = [r for r in rows if kb_ask.score(r, metric) == best]
    return {"keys": {key_of(r) for r in rows}, "rows": rows, "pool": pool}

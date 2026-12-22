"""KB 검사의 오류 주입 비교: graph.ttl 사본에 오류를 하나씩 넣고 어느 조건이 잡는지 셉니다.

조건: shapes(pyshacl) / shapes_vocab(pyshacl + vocab_check) / closed(닫힌 shapes의 pyshacl).

    uv run python -m paper_research_agent.kb_check_eval      # eval/runs/kb_check.json
"""
import json
import random

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace

from paper_research_agent import kb_check
from paper_research_agent.kbdefs import KBN

OLD_NS = Namespace("https://hwan6615.github.io/ontology-llm-wiki/ns#")  # 옛 T-box의 네임스페이스
CONDITIONS = ("shapes", "shapes_vocab", "closed")
CASES = 5
SEED = 0


def _pick(rng, g, predicate):
    """predicate를 가진 트리플 하나. 그래프를 읽는 순서에 기대지 않도록 정렬한 뒤 고릅니다."""
    return rng.choice(sorted(g.triples((None, predicate, None))))


def _node(rng, g, cls):
    return rng.choice(sorted(g.subjects(RDF.type, cls)))


def _replace(g, triple, new):
    g.remove(triple)
    g.add(new)


def invented_predicate(g, rng, i):
    g.add((_node(rng, g, KBN.Result), KBN.outperforms, _node(rng, g, KBN.Method)))


def invented_class(g, rng, i):
    g.add((KBN[f"x{i}"], RDF.type, KBN.Benchmark))
    g.add((KBN[f"x{i}"], RDFS.label, Literal("Benchmark")))


def typo_optional_predicate(g, rng, i):
    s, p, o = _pick(rng, g, KBN.buildsOn)
    _replace(g, (s, p, o), (s, KBN.buildOn, o))


def typo_required_predicate(g, rng, i):
    s, p, o = _pick(rng, g, KBN.onDataset)
    _replace(g, (s, p, o), (s, KBN.onDataSet, o))


def foreign_namespace_predicate(g, rng, i):
    g.add((_node(rng, g, KBN.Method), OLD_NS["extends"], _node(rng, g, KBN.Method)))


def wrong_target_type(g, rng, i):
    g.add((_node(rng, g, KBN.Method), KBN.comparedWith, _node(rng, g, KBN.Dataset)))


def missing_evidence(g, rng, i):
    g.remove(_pick(rng, g, KBN.evidence))


def value_out_of_range(g, rng, i):
    s, p, o = _pick(rng, g, KBN.Rat1)
    _replace(g, (s, p, o), (s, p, Literal("120.0", datatype=XSD.decimal)))


def wrong_datatype(g, rng, i):
    s, p, o = _pick(rng, g, KBN.Rat1)
    _replace(g, (s, p, o), (s, p, Literal(str(o))))


def bad_direction(g, rng, i):
    s, p, o = _pick(rng, g, KBN["direction"])
    _replace(g, (s, p, o), (s, p, Literal("t2v")))


def recall_order(g, rng, i):
    pairs = sorted((s, a, b) for s, a in g.subject_objects(KBN.Rat1) for b in g.objects(s, KBN.Rat5) if a.toPython() < b.toPython())
    s, a, b = rng.choice(pairs)
    _replace(g, (s, KBN.Rat1, a), (s, KBN.Rat1, b))
    _replace(g, (s, KBN.Rat5, b), (s, KBN.Rat5, a))


ERRORS = {
    "지어낸 술어": invented_predicate,
    "지어낸 클래스": invented_class,
    "선택 술어 오타(buildOn)": typo_optional_predicate,
    "필수 술어 오타(onDataSet)": typo_required_predicate,
    "다른 네임스페이스 술어": foreign_namespace_predicate,
    "잘못된 대상 타입": wrong_target_type,
    "근거 누락": missing_evidence,
    "범위를 벗어난 수치": value_out_of_range,
    "수치가 문자열": wrong_datatype,
    "모르는 방향 값": bad_direction,
    "R@1 > R@5": recall_order,
}


def findings(data: Graph, shapes: Graph, closed: Graph) -> dict:
    open_found = kb_check.shacl(data, shapes)
    return {"shapes": open_found, "shapes_vocab": open_found | kb_check.undeclared(data),
            "closed": kb_check.shacl(data, closed)}


def run(cases: int = CASES, seed: int = SEED, errors: dict = None) -> dict:
    base = Graph().parse(kb_check.GRAPH)
    shapes, closed = kb_check.load_shapes(), kb_check.load_shapes(closed=True)
    baseline = findings(base, shapes, closed)
    result = {"cases_per_type": cases, "seed": seed, "triples": len(base),
              "baseline": {c: len(v) for c, v in baseline.items()}, "detected": {}}
    for name, inject in (errors or ERRORS).items():
        rng = random.Random(f"{seed}-{name}")
        counts = dict.fromkeys(CONDITIONS, 0)
        for i in range(cases):
            data = Graph()
            data += base
            inject(data, rng, i)
            for condition, found in findings(data, shapes, closed).items():
                counts[condition] += bool(found - baseline[condition])
        result["detected"][name] = counts
    return result


def table(result: dict) -> str:
    n = result["cases_per_type"]
    lines = ["| 넣은 오류 | shapes | shapes + vocab_check | 닫힌 shapes |", "| --- | --- | --- | --- |"]
    for name, counts in result["detected"].items():
        lines.append(f"| {name} | " + " | ".join(f"{counts[c]}/{n}" for c in CONDITIONS) + " |")
    total = len(result["detected"]) * n
    lines.append("| 합계 | " + " | ".join(f"{sum(v[c] for v in result['detected'].values())}/{total}" for c in CONDITIONS) + " |")
    return "\n".join(lines)


def main() -> None:
    result = run()
    out = kb_check.ROOT / "eval" / "runs" / "kb_check.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("원본 그래프의 위반:", result["baseline"])
    print(table(result))


if __name__ == "__main__":
    main()

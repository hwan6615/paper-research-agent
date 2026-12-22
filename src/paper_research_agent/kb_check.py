"""kb/graph.ttl 검사: SHACL(pyshacl)과 닫힌 세계 어휘 검사(open-ontologies-lite의 vocab_check).

개발 의존성(pyshacl, open-ontologies-lite)이 필요합니다. LLM은 쓰지 않습니다.

    uv run python -m paper_research_agent.kb_check            # 검사. 문제가 있으면 종료 코드 1
"""
import sys
from pathlib import Path

from rdflib import RDF, BNode, Graph, Literal, Namespace
from rdflib.collection import Collection

ROOT = Path(__file__).resolve().parents[2]
GRAPH = ROOT / "kb" / "graph.ttl"
TBOX = ROOT / "schema" / "kb_tbox.ttl"
SHAPES = ROOT / "schema" / "kb_shapes.ttl"
SH = Namespace("http://www.w3.org/ns/shacl#")


def load_shapes(closed: bool = False) -> Graph:
    """shapes를 읽습니다. closed면 shape에 적지 않은 속성도 위반으로 봅니다(rdf:type은 예외)."""
    shapes = Graph().parse(SHAPES)
    if closed:
        for shape in list(shapes.subjects(RDF.type, SH.NodeShape)):
            ignored = BNode()
            Collection(shapes, ignored, [RDF.type])
            shapes.add((shape, SH.closed, Literal(True)))
            shapes.add((shape, SH.ignoredProperties, ignored))
    return shapes


def shacl(data: Graph, shapes: Graph) -> set:
    """SHACL 위반 집합. 원소는 (대상, 경로, 제약 종류) 문자열입니다."""
    from pyshacl import validate

    _, report, _ = validate(data, shacl_graph=shapes, inference="none")
    found = set()
    for result in report.subjects(RDF.type, SH.ValidationResult):
        found.add(tuple(str(report.value(result, p) or "") for p in
                        (SH.focusNode, SH.resultPath, SH.sourceConstraintComponent)))
    return found


def undeclared(data: Graph) -> set:
    """T-box에 선언하지 않은 술어와 클래스. T-box의 네임스페이스만 봅니다(다른 네임스페이스는 검사하지 않음)."""
    from open_ontologies_lite.vocab_check import vocab_check

    report = vocab_check(TBOX.read_text(encoding="utf-8"), data.serialize(format="turtle"))
    # 라이브러리의 predicates_checked는 rdf:type 같은 표준 술어도 셉니다. T-box 네임스페이스의 용어가 있는지를 따로 봅니다.
    terms = {str(t) for t in data.predicates()} | {str(t) for t in data.objects(None, RDF.type)}
    if not any(t.startswith(ns) for t in terms for ns in report["checked_namespaces"]):
        raise RuntimeError(f"어휘 검사가 아무것도 검사하지 않았습니다: {report}")
    return set(report["undeclared_terms"])


def empty_targets(data: Graph, shapes: Graph) -> set:
    """대상이 하나도 없는 shape의 클래스. 네임스페이스가 어긋나면 SHACL은 아무것도 보지 않고 통과합니다."""
    return {str(cls) for cls in shapes.objects(None, SH.targetClass) if (None, RDF.type, cls) not in data}


def check(data: Graph) -> dict:
    """저장소에서 쓰는 검사: 닫힌 shapes + 어휘 검사 + 빈 대상 확인."""
    shapes = load_shapes(closed=True)
    return {"empty_targets": sorted(empty_targets(data, shapes)), "shacl": sorted(shacl(data, shapes)),
            "undeclared": sorted(undeclared(data))}


def main() -> None:
    report = check(Graph().parse(GRAPH))
    for name, items in report.items():
        print(f"{name}: {len(items)}건")
        for item in items[:30]:
            print("  ", item)
    sys.exit(1 if any(report.values()) else 0)


if __name__ == "__main__":
    main()

"""graph.ttl 검사(SHACL + 어휘 검사). graph.ttl이 바뀌면 여기서 걸립니다."""
import pytest
from rdflib import RDF, Graph, Literal

from paper_research_agent import kb_check, kb_check_eval as ev
from paper_research_agent.kbdefs import KBN


@pytest.fixture(scope="module")
def graph():
    return Graph().parse(kb_check.GRAPH)


def test_the_repository_graph_passes(graph):
    assert kb_check.check(graph) == {"empty_targets": [], "shacl": [], "undeclared": []}


def test_a_namespace_mismatch_is_not_a_silent_pass():
    """옛 schema/shapes.ttl처럼 대상 클래스가 그래프에 없으면 SHACL은 통과하므로 따로 잡습니다."""
    other = Graph().parse(data="@prefix x: <https://example.org/> . x:a a x:Method .", format="turtle")
    shapes = kb_check.load_shapes()
    assert kb_check.shacl(other, shapes) == set()
    assert len(kb_check.empty_targets(other, shapes)) == 4
    with pytest.raises(RuntimeError):
        kb_check.undeclared(other)  # 검사할 술어가 T-box 네임스페이스에 없어도 rdf:type만 있으면 통과가 아니어야 함


def test_closed_shapes_allow_type_but_not_unlisted_properties():
    data = Graph()
    data.add((KBN.d_x, RDF.type, KBN.Dataset))
    data.add((KBN.d_x, KBN.alias, Literal("x")))
    data.add((KBN.d_x, ev.RDFS.label, Literal("x")))
    assert kb_check.shacl(data, kb_check.load_shapes()) == set()
    found = kb_check.shacl(data, kb_check.load_shapes(closed=True))
    assert [(path, component.rsplit("#")[-1]) for _, path, component in found] == [(str(KBN.alias), "ClosedConstraintComponent")]


def test_each_check_has_its_own_blind_spot():
    """어휘 검사는 T-box 네임스페이스만 보고, 닫힌 shapes는 타입 있는 대상만 봅니다."""
    errors = {k: ev.ERRORS[k] for k in ("지어낸 클래스", "다른 네임스페이스 술어", "선택 술어 오타(buildOn)")}
    detected = ev.run(cases=1, errors=errors)["detected"]
    assert detected["지어낸 클래스"] == {"shapes": 0, "shapes_vocab": 1, "closed": 0}
    assert detected["다른 네임스페이스 술어"] == {"shapes": 0, "shapes_vocab": 0, "closed": 1}
    assert detected["선택 술어 오타(buildOn)"] == {"shapes": 0, "shapes_vocab": 1, "closed": 1}

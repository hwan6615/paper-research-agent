"""지식 베이스 MCP 도구 서버(stdio). 실행: uv run python -m paper_research_agent.mcp_server

도구 6개와 리소스 둘(kb://datasets, kb://methods)을 노출합니다. 반환은 Pydantic 모델이라 스키마가 자동으로 만들어집니다.
설명(docstring)은 모델이 도구를 고를 때 읽으므로 질문 예와 함께 영어로 적습니다(기존 kb_ask.TOOLS와 같은 방식).
"""
import json
from functools import lru_cache
from typing import Literal, Optional

from mcp.server.mcpserver import MCPServer

from . import kb_ask, kbtools, reading, topic_search
from .models import FoundPage, RelationSet, ResultSet, TableRowCheck, WikiHits, WikiPage

mcp = MCPServer("paper-research-agent", instructions=(
    "Tools over a knowledge graph and wiki of 33 video-retrieval papers. Methods and datasets may be given as written "
    "in the question; the server matches the names. Every row carries its evidence; rows and notes are produced by code."))


@lru_cache(maxsize=1)
def kb() -> kb_ask.KnowledgeBase:
    return kb_ask.KnowledgeBase()


@mcp.resource("kb://datasets")
def datasets() -> str:
    """Datasets in the knowledge base: {key: [labels]} as JSON. The first label is the display name."""
    return json.dumps(kb().kb["datasets"], ensure_ascii=False)


@mcp.resource("kb://methods")
def methods() -> str:
    """Method names in the knowledge base as JSON: alias {key: id}, surfaces {name: id}, labels {id: label}, and
    reported (labels of methods with results). The agent uses them to read method names in questions."""
    return json.dumps(reading.method_table(kb()), ensure_ascii=False)


Metric = Literal["R@1", "R@5", "R@10", "MdR", "MnR"]


@mcp.tool()
def find_relations(method: str, relation: Literal["builds_on", "compared_with"],
                   direction: Literal["incoming", "outgoing"]) -> RelationSet:
    """Relations between methods, each row with the evidence from the papers.
    relation builds_on, incoming: methods that build on X ('Which methods build on X?').
    relation builds_on, outgoing: what X builds on ('What does X build on?').
    relation compared_with, incoming: papers whose tables compare against X ('Which papers compare against X?').
    relation compared_with, outgoing: what X's own paper compares X against ('What baselines does X use?')."""
    return kbtools.find_relations(kb(), method, relation, direction)


@mcp.tool()
def rank_results(dataset: Optional[str] = None, metric: Metric = "R@1",
                 direction: Literal["text-to-video", "video-to-text"] = "text-to-video",
                 than_method: Optional[str] = None, among: Optional[list[str]] = None,
                 ranks: bool = False) -> ResultSet:
    """Methods ranked by a metric on a dataset, within each comparable test split.
    With than_method, only methods whose reported result is higher than that method's on the same split
    ('Which methods report a higher R@1 than X on D?'); the reference rows are marked and come first.
    With among (method names from an earlier lookup), only those methods are ranked ('Among the papers that compared
    with X, which is best on D?'); an empty list means no candidates.
    MdR and MnR (median and mean rank, lower is better) are known for some papers only; ranks adds both to the rows
    when ranking by another metric."""
    return kbtools.rank_results(kb(), dataset, metric, direction, than_method, among, ranks)


@mcp.tool()
def compare_methods(method: Optional[str] = None, other_method: Optional[str] = None, dataset: Optional[str] = None,
                    metric: Metric = "R@1", direction: Literal["text-to-video", "video-to-text"] = "text-to-video",
                    ranks: bool = False) -> ResultSet:
    """The reported results of a method, optionally on one dataset. Give other_method to compare two named methods:
    both methods' rows come back, comparable only where the test split (split_group) is the same.
    ranks adds MdR and MnR (median and mean rank, lower is better) to the rows."""
    return kbtools.compare_methods(kb(), method, other_method, dataset, metric, direction, ranks)


@mcp.tool()
def read_wiki(paper_id: Optional[str] = None, method: Optional[str] = None, max_chars: int = kb_ask.WIKI_CHARS) -> WikiPage:
    """The wiki page of a paper: how a method works or what a paper does. Give paper_id (arXiv id), or give method
    to read the page of the paper that introduced it. No table lookup."""
    return kbtools.read_wiki(kb(), paper_id, method, max_chars)


@mcp.tool()
def search_wiki(query: str) -> WikiHits:
    """Search the wiki by topic when no method is named: which papers deal with an idea ('Which methods use captions?'), or
    what a term, metric or dataset means ('What is MdR?'). Returns the best matching parts of paper and term pages. It is a
    search, so the list of papers may be incomplete."""
    found = topic_search.index().search(query)
    return WikiHits(pages=[FoundPage(page=p, text=t) for p, t in found],
                    notes=["these pages were found by a topic search; other papers may also fit"])


@mcp.tool()
def check_table_row(paper_id: str, method: str, value: Optional[float] = None, table: Optional[str] = None) -> TableRowCheck:
    """Check a result against the paper's own table. Finds the rows of the method in the tables of the paper (arXiv id)
    and, if value is given, whether that number appears in the row. Use it to verify a number before stating it.
    Fails if the paper text is not available on the server."""
    return kbtools.check_table_row(paper_id, method, value, table)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

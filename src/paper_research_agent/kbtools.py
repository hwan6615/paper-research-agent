"""지식 베이스 도구 5개의 구현. MCP 서버(mcp_server.py)가 이 함수들을 노출합니다.

앞의 세 도구(find_relations, rank_results, compare_methods)와 read_wiki는 kb_ask.run을 그대로 부릅니다.
조회 로직을 새로 쓰지 않아서 0단계와 같은 행, 같은 메모가 나옵니다. 새로 쓴 것은 check_table_row뿐입니다.

도구와 kb_ask의 질의 이름(plan의 tool)의 대응:
  find_relations   methods_built_on_method / bases_of_method / papers_using_method_as_baseline / baselines_of_method
  rank_results     best / higher_than
  compare_methods  results (방법 하나 또는 두 방법)
  read_wiki        describe, 그리고 질의가 돌려준 논문의 위키 읽기
  check_table_row  (새로 만듦) 원문 표에서 방법의 행과 수치를 확인
"""
import re
from typing import Optional

from mcp.server.mcpserver.exceptions import ToolError

from . import kb_ask, names, tables
from .kbdefs import PARSED, WIKI, page_body
from .models import RelationRow, RelationSet, ResultRow, ResultSet, TableRow, TableRowCheck, WikiPage

RELATION_TOOL = {("builds_on", "incoming"): "methods_built_on_method", ("builds_on", "outgoing"): "bases_of_method",
                 ("compared_with", "incoming"): "papers_using_method_as_baseline",
                 ("compared_with", "outgoing"): "baselines_of_method"}
INCOMING = {"methods_built_on_method", "papers_using_method_as_baseline"}


def _plan(tool: str, method=None, other_method=None, dataset=None, metric="R@1", direction="text-to-video",
          among=None, ranks=False) -> dict:
    p = {"tool": tool, "method": method, "other_method": other_method, "dataset": dataset,
         "metric": metric, "direction": direction}
    if among is not None:  # 없으면 plan에 넣지 않아 기존 질의와 같음
        p["among"] = among
    if ranks:
        p["ranks"] = True
    return p


def find_relations(kb, method: str, relation: str, direction: str) -> RelationSet:
    rows, papers, notes = kb_ask.run(kb, _plan(RELATION_TOOL[(relation, direction)], method))
    return RelationSet(rows=[RelationRow.from_row(r) for r in rows], papers=papers, notes=notes)


def rank_results(kb, dataset: Optional[str], metric: str = "R@1", direction: str = "text-to-video",
                 than_method: Optional[str] = None, among: Optional[list] = None, ranks: bool = False) -> ResultSet:
    tool = "higher_than" if than_method else "best"
    rows, papers, notes = kb_ask.run(kb, _plan(tool, than_method, None, dataset, metric, direction, among, ranks))
    return ResultSet(rows=[ResultRow.from_row(r) for r in rows], papers=papers, notes=notes)


def compare_methods(kb, method: Optional[str], other_method: Optional[str] = None, dataset: Optional[str] = None,
                    metric: str = "R@1", direction: str = "text-to-video", ranks: bool = False) -> ResultSet:
    rows, papers, notes = kb_ask.run(kb, _plan("results", method, other_method, dataset, metric, direction, ranks=ranks))
    return ResultSet(rows=[ResultRow.from_row(r) for r in rows], papers=papers, notes=notes)


def read_wiki(kb, paper_id: Optional[str] = None, method: Optional[str] = None,
              max_chars: int = kb_ask.WIKI_CHARS) -> WikiPage:
    """paper_id로 읽거나, 방법 이름으로 그 방법을 낸 논문을 찾아 읽습니다."""
    notes = []
    if paper_id is None and method:
        _, papers, notes = kb_ask.run(kb, _plan("describe", method))
        paper_id = papers[0] if papers else None
    path = WIKI / "papers" / f"{paper_id}.md" if paper_id and re.fullmatch(r"[\w.\-]+", paper_id) else None
    if path is None or not path.exists():
        return WikiPage(paper=paper_id, found=False, text="", truncated=False, notes=notes)
    body = page_body(path.read_text(encoding="utf-8"))
    return WikiPage(paper=paper_id, found=True, text=body[:max_chars], truncated=len(body) > max_chars, notes=notes)


def check_table_row(paper_id: str, method: str, value: Optional[float] = None, table: Optional[str] = None) -> TableRowCheck:
    """원문(raw/parsed)의 표에서 방법의 행을 찾고, 수치가 그 행에 있는지 봅니다. 원문이 없으면 ToolError."""
    if not re.fullmatch(r"\d{4}\.\d{4,5}", paper_id):
        raise ToolError(f"arXiv id가 아닙니다: {paper_id}")
    path = PARSED / f"{paper_id}.md"
    if not path.exists():
        raise ToolError(f"원문이 없습니다: raw/parsed/{paper_id}.md (README의 원문 준비 참고)")
    wanted = names.key(method)
    found = []
    for t in tables.tables(path.read_text(encoding="utf-8")):
        if table and t["number"] != table.removeprefix("Table").strip():
            continue
        header = [" | ".join(r) for r in t["rows"][:2]]
        for cells in t["rows"]:
            label = next((c for c in cells[:2] if tables.is_text(c)), "")
            base = names.key(re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", label))
            if not wanted or not base or not (base == wanted or base.startswith(wanted)):
                continue
            hit = None if value is None else any(
                (v := tables.value(c)) is not None and abs(v - value) < 1e-6 for c in cells)
            found.append(TableRow(table=t["number"], caption=t["caption"], match="exact" if base == wanted else "prefix",
                                  row="| " + " | ".join(cells) + " |", header=header, value_found=hit))
    ok = any(r.value_found for r in found) if value is not None else bool(found)
    return TableRowCheck(paper=paper_id, method=method, value=value, found=ok, rows=found)

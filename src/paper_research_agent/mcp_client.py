"""MCP 도구를 거쳐 답하는 클라이언트. kb_ask.ask와 같은 단계(plan, 조회, 위키, 답 쓰기)를 밟되,
조회와 위키 읽기를 직접 호출하지 않고 MCP 도구로 합니다. 답 쓰기는 kb_ask.answer_with를 그대로 씁니다.

plan(질의 고르기)은 아직 모델이 kb_ask.TOOLS 하나를 고르는 방식 그대로입니다(Router와 다단계는 2단계 이후).
plan을 도구 호출로 바꾸는 규칙이 plan_to_call입니다.
"""
import json
from types import SimpleNamespace
from typing import Optional

from mcp import Client

from . import kb_ask
from .models import RelationRow, RelationSet, ResultRow, ResultSet, WikiHits, WikiPage
from .kbtools import INCOMING, RELATION_TOOL

TOOL_OF_PLAN = {v: k for k, v in RELATION_TOOL.items()}  # 질의 이름 -> (관계, 방향)


def plan_to_call(p: dict) -> Optional[tuple]:
    """plan(kb_ask.plan의 출력)을 (도구 이름, 인자)로. 도구를 부를 필요가 없으면 None(방법 이름이 없는 관계 질문)."""
    tool = p["tool"]
    if tool in TOOL_OF_PLAN:
        if not p.get("method"):
            return None
        relation, direction = TOOL_OF_PLAN[tool]
        return "find_relations", {"method": p["method"], "relation": relation, "direction": direction}
    common = {"metric": p["metric"], "direction": p["direction"], **({"ranks": True} if p.get("ranks") else {})}
    if tool in ("best", "higher_than"):
        return "rank_results", {"dataset": p.get("dataset"), **common,
                                "than_method": p.get("method") if tool == "higher_than" else None,
                                **({"among": p["among"]} if p.get("among") is not None else {})}
    if tool == "results":
        return "compare_methods", {"method": p.get("method"), "other_method": p.get("other_method"),
                                   "dataset": p.get("dataset"), **common}
    if tool == "search":
        return "search_wiki", {"query": p["query"]}
    return "read_wiki", {"method": p.get("method")}  # describe


class KBClient:
    """MCP 세션 위에서 plan을 실행합니다. server는 Client가 받는 것(MCPServer 인스턴스, StdioServerParameters 등)."""

    def __init__(self, server):
        self._client = Client(server)
        self.client = None

    async def __aenter__(self) -> "KBClient":
        self.client = await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self._client.__aexit__(*exc)

    async def call(self, name: str, arguments: dict) -> dict:
        result = await self.client.call_tool(name, arguments)
        if result.is_error:
            raise RuntimeError(f"{name}: {[getattr(c, 'text', c) for c in result.content]}")
        return result.structured_content

    async def datasets(self) -> dict:
        res = await self.client.read_resource("kb://datasets")
        return json.loads(res.contents[0].text)

    async def methods(self) -> dict:
        res = await self.client.read_resource("kb://methods")
        return json.loads(res.contents[0].text)

    async def run_plan(self, p: dict) -> tuple:
        """(행 dict 목록, 논문 목록, 메모 목록). kb_ask.run(kb, p)와 같은 형태입니다."""
        call = plan_to_call(p)
        if call is None:
            return [], [], []
        name, args = call
        data = await self.call(name, args)
        if name == "find_relations":
            out = RelationSet.model_validate(data)
            with_paper = p["tool"] in INCOMING
            return [r.to_row(with_paper) for r in out.rows], out.papers, out.notes
        if name == "read_wiki":
            page = WikiPage.model_validate(data)
            return [], [page.paper] if page.paper else [], page.notes
        out = ResultSet.model_validate(data)
        return [r.to_row() for r in out.rows], out.papers, out.notes

    async def search(self, p: dict) -> tuple:
        """주제 검색. ({페이지: 맞은 부분의 글}, 메모)."""
        name, args = plan_to_call(p)
        out = WikiHits.model_validate(await self.call(name, args))
        return {h.page: h.text for h in out.pages}, out.notes

    async def wiki(self, papers: list) -> dict:
        """논문 id -> 위키 본문. 위키가 없는 논문은 넣지 않습니다."""
        found = {}
        for a in papers:
            page = WikiPage.model_validate(await self.call("read_wiki", {"paper_id": a}))
            if page.found:
                found[a] = page.text
        return found


async def ask(client: KBClient, question: str) -> dict:
    """kb_ask.ask와 같은 반환 형식. 모델 호출(plan, 답 쓰기)은 동기 호출이라 이벤트 루프를 잠시 막습니다."""
    datasets = SimpleNamespace(kb={"datasets": await client.datasets()})
    p = kb_ask.plan(datasets, question)
    rows, papers, notes = await client.run_plan(p)
    wiki = await client.wiki(papers)
    return kb_ask.answer_with(question, p, rows, papers, notes, wiki)

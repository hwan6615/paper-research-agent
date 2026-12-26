"""MCP 도구의 반환 타입(Pydantic). 스키마가 자동으로 만들어지고 결과가 검증됩니다.

kb_ask가 쓰는 행(dict)과 서로 바꿀 수 있어야 해서(0단계와 같은 프롬프트를 만들려고) 필드 순서를 행의 키 순서와
같게 두었습니다. dict로 되돌릴 때는 to_row()를 씁니다. 지표 키(R@1)는 필드 이름에 쓸 수 없어 r1, r5, r10으로 둡니다.
"""
from typing import Optional

from pydantic import BaseModel, Field

METRIC_KEYS = {"R@1": "r1", "R@5": "r5", "R@10": "r10", "MdR": "mdr", "MnR": "mnr"}


class ResultRow(BaseModel):
    """논문이 보고한 결과 한 행(방법, 데이터셋, 분할, 설정, 지표)."""
    method: str
    paper: Optional[str] = Field(description="방법을 낸 논문의 arXiv id. 코퍼스 밖 방법이면 비어 있음")
    dataset: str
    split: str
    setting: str
    direction: str = Field(description="text-to-video 또는 video-to-text")
    r1: Optional[float] = Field(None, description="R@1")
    r5: Optional[float] = Field(None, description="R@5")
    r10: Optional[float] = Field(None, description="R@10")
    mdr: Optional[float] = Field(None, description="MdR(중앙값 순위, 낮을수록 좋음). 물었고 값이 있을 때만")
    mnr: Optional[float] = Field(None, description="MnR(평균 순위, 낮을수록 좋음). 물었고 값이 있을 때만")
    evidence: str = Field(description="근거: 논문 id와 표 번호")
    warning: Optional[str] = Field(None, description="코드가 붙인 경고(표 오독 가능성 등)")
    split_group: Optional[str] = Field(None, description="직접 비교할 수 있는 시험 분할 묶음")
    role: Optional[str] = Field(None, description="비교 질의에서 이 행의 역할(기준 행, 더 높은 행 등)")

    @classmethod
    def from_row(cls, row: dict) -> "ResultRow":
        data = {METRIC_KEYS.get(k, k): v for k, v in row.items()}
        return cls.model_validate(data)

    def to_row(self) -> dict:
        """kb_ask의 행 dict로. 원래 행에 없던 선택 키(mdr, mnr, warning, split_group, role)는 값이 없으면 넣지 않습니다."""
        out = {}
        for name in type(self).model_fields:
            value = getattr(self, name)
            if name in ("mdr", "mnr", "warning", "split_group", "role") and value is None:
                continue
            out[{v: k for k, v in METRIC_KEYS.items()}.get(name, name)] = value
        return out


class RelationRow(BaseModel):
    """방법 사이의 관계 한 행(builds_on, compared_with)과 그 근거."""
    relation: str
    method: str
    evidence: list[str] = Field(description="근거 줄. 논문 id, 표나 문장, 논문에 적힌 이름")
    warning: Optional[str] = None
    paper: Optional[str] = Field(None, description="들어오는 관계에서만 채워짐: 그 방법을 낸 논문")

    @classmethod
    def from_row(cls, row: dict) -> "RelationRow":
        return cls.model_validate(row)

    def to_row(self, with_paper: bool) -> dict:
        """들어오는 관계 행에만 paper 키가 있습니다(나가는 관계 행에는 없음)."""
        out = {"relation": self.relation, "method": self.method, "evidence": self.evidence}
        if self.warning is not None:
            out["warning"] = self.warning
        if with_paper:
            out["paper"] = self.paper
        return out


class ResultSet(BaseModel):
    rows: list[ResultRow]
    papers: list[str] = Field(description="답에 위키를 붙일 논문 id(최대 3)")
    notes: list[str] = Field(description="코드가 붙인 메모: 못 찾은 이름, 기준값, 비교할 수 없는 행 수 등")


class RelationSet(BaseModel):
    rows: list[RelationRow]
    papers: list[str]
    notes: list[str]


class WikiPage(BaseModel):
    paper: Optional[str] = Field(description="읽은 논문 id. 방법 이름을 못 찾았으면 비어 있음")
    found: bool = Field(description="그 논문의 위키 페이지가 있는가")
    text: str = Field(description="위키 본문(링크 목록 제외). max_chars에서 잘림")
    truncated: bool
    notes: list[str]


class FoundPage(BaseModel):
    page: str = Field(description="논문 id, 또는 'term 이름'(용어 페이지)")
    text: str = Field(description="맞은 부분의 위키 본문")


class WikiHits(BaseModel):
    pages: list[FoundPage]
    notes: list[str]


class TableRow(BaseModel):
    table: Optional[str] = Field(description="표 번호(Table 4면 4). 제목을 못 읽으면 비어 있음")
    caption: str
    match: str = Field(description="exact: 행 이름이 같음, prefix: 행 이름이 방법 이름으로 시작함")
    row: str = Field(description="원문 표의 그 행 그대로")
    header: list[str] = Field(description="그 표의 머리 행들")
    value_found: Optional[bool] = Field(description="요청한 수치가 이 행에 있는가. 수치를 주지 않았으면 비어 있음")


class TableRowCheck(BaseModel):
    paper: str
    method: str
    value: Optional[float]
    found: bool = Field(description="수치를 주었으면 수치까지 있는 행이 있는가, 주지 않았으면 방법 행이 있는가")
    rows: list[TableRow]

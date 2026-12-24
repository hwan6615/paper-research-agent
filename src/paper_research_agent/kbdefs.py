"""경로와 지식 베이스 상수. ontology-llm-wiki에서 아래 것들을 그대로 옮겼습니다.

- download_papers.ROOT (경로 계산만 이 레포 구조에 맞게 바꿈)
- kb_build.KB, KBN, METRICS, node(), dataset_node()
- wiki.page_body()
질의에 필요한 것만 가져왔고, 지식 베이스를 만드는 코드(kb_build, wiki 생성)는 가져오지 않습니다.
"""
import os
import re
from pathlib import Path

from rdflib import Namespace

# 환경 변수 PRA_ROOT로 데이터 위치를 바꿀 수 있습니다. 기본은 이 레포의 최상위 폴더입니다.
ROOT = Path(os.environ.get("PRA_ROOT") or Path(__file__).resolve().parents[2])
KB = ROOT / "kb"
WIKI = ROOT / "wiki" / "text_all"
RUNS = ROOT / "eval" / "runs"
PARSED = ROOT / "raw" / "parsed"  # 논문 원문(마크다운). 커밋하지 않으며 표 행 대조 도구에만 필요합니다
KBN = Namespace("https://hwan6615.github.io/ontology-llm-wiki/kb#")
METRICS = ("R@1", "R@5", "R@10")
RANK_METRICS = ("MdR", "MnR")  # 정답이 나온 순위. 낮을수록 좋음. 값은 kb/rank_metrics.json(rank_metrics.py가 만듦)


def node(mid: str):
    return KBN["m_" + re.sub(r"[^A-Za-z0-9_]", "_", mid)[:120]]


def dataset_node(k: str):
    return KBN["d_" + k.replace("+", "plus")]


def page_body(page: str) -> str:
    """링크 목록에는 결과가 없고, 엔티티 처리에 따라 목록만 달라져도 답이 흔들려 답할 때는 넘기지 않습니다."""
    return page.split("\n## Linked pages\n")[0]

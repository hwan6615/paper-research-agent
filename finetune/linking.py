"""5단계 비교의 이름 잇기와 코드 보정. 구현은 src의 reading.py이고, 측정 때와 같게 별칭표의 표기만 찾습니다(fuzzy=False).

korean=False면 지금까지의 코드 그대로(지식 베이스의 이름 잇기)이고, True면 한글 별칭표를 더합니다.
"""
from paper_research_agent.reading import (HANGUL, Catalog, correct, ko_key, method_table, stated_direction,  # noqa: F401
                                          stated_metric)


class Linker(Catalog):
    def __init__(self, kb, korean: bool):
        super().__init__(method_table(kb), kb.kb["datasets"], korean=korean, fuzzy=False)
        self.kb = kb

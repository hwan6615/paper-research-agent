"""조금 다른 이름을 자료의 이름에 잇는 규칙. 지식 베이스(kb_ask)와 질문 읽기(reading)가 함께 씁니다.

오타(CLIP4Clp)와 줄인 이름(Cap4Vid)은 잇고, 이름이 비슷한 다른 방법(BLIP-2, VideoCLIP-XL, CLIP-ViT)은 잇지 않습니다.
"""
import difflib
import re

GUARD = True  # False면 고치기 전처럼 비슷하기만 하면 잇습니다(비교 실험용)
CUTOFF = 0.85


def same_method(asked: str, known: str) -> bool:
    """이름 키 asked가 known의 오타나 줄임으로 볼 만한가. 숫자가 다르거나, 뒤에 무엇이 더 붙었거나(버전, 크기),
    짧은 이름의 끝 글자만 다르면(ViT와 ViP) 다른 방법으로 봅니다."""
    if re.findall(r"\d+", asked) != re.findall(r"\d+", known) or asked.startswith(known):
        return asked == known + known[-1:] and known[-1:].isalpha()  # 끝 글자를 겹쳐 친 것(DiffusionRett)
    return not (len(asked) == len(known) <= 8 and asked[:-1] == known[:-1])


def closest(key: str, alias, guard: bool = None):
    """alias의 키 중 key와 가장 비슷한 것. 이을 만한 것이 없으면 None."""
    guard = GUARD if guard is None else guard
    found = difflib.get_close_matches(key, alias, n=10 if guard else 1, cutoff=CUTOFF)
    return next((k for k in found if not guard or same_method(key, k)), None)

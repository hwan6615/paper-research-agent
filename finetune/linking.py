"""이름 잇기(한글 별칭표)와 코드 보정. finetuning과 비교하는 "코드 보정" 조건입니다.

보정 규칙은 dev 질문의 표현만 보고 썼습니다(LoRA를 dev로 조정하는 것과 같은 조건). 봉인 질문을 보고 고치지 않습니다.
"""
import json
import re
from pathlib import Path

from paper_research_agent import verifier

DATA = Path(__file__).resolve().parents[1] / "data" / "finetune"
HANGUL = re.compile("[가-힣]")


def ko_key(text: str) -> str:
    return re.sub(r"[\s\-_]", "", (text or "").lower())


def pattern(surface: str) -> re.Pattern:
    """질문에서 이름을 찾는 정규식. 띄어쓰기와 -는 무시합니다. 짧은 영어 이름(CE, PO 등)은 대소문자를 가립니다."""
    if HANGUL.search(surface):
        return re.compile(r"[\s\-]*".join(map(re.escape, ko_key(surface))), re.I)
    parts = re.findall(r"[A-Za-z]+|\d+|\+", surface)
    body = r"[\s\-]*".join(map(re.escape, parts))
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9+])", re.I if len(surface) > 4 else 0)


class Linker:
    """korean=False면 지금 코드 그대로(kb.method, kb.dataset)이고, True면 한글 별칭표를 더합니다."""

    def __init__(self, kb, korean: bool):
        self.kb, self.korean = kb, korean
        table = json.loads((DATA / "aliases_ko.json").read_text(encoding="utf-8")) if korean else {"methods": {}, "datasets": {}}
        self.ko_method = {ko_key(a): kb.method(name) for name, more in table["methods"].items() if kb.method(name) for a in more}
        self.ko_dataset = {ko_key(a): kb.dataset(name) for name, more in table["datasets"].items() if kb.dataset(name) for a in more}
        methods = {name: mid for mid, m in kb.kb["methods"].items() for name in [m["label"]] + m["aliases"]}
        self.method_surfaces = self._surfaces({**{n: kb.method(n) for n in methods if len(n) > 1}, **self.ko_method})
        datasets = {label: key for key, labels in kb.kb["datasets"].items() for label in labels}
        self.dataset_surfaces = self._surfaces({**datasets, **self.ko_dataset})

    @staticmethod
    def _surfaces(table: dict) -> list:
        """긴 이름부터 찾아, CLIP4Clip 안의 CLIP이 따로 잡히지 않게 합니다."""
        return [(pattern(s), i) for s, i in sorted(table.items(), key=lambda kv: -len(kv[0])) if i]

    def method(self, name):
        if name and HANGUL.search(name) and self.korean:
            return self.ko_method.get(ko_key(name))
        return self.kb.method(name)

    def dataset(self, name):
        if name and HANGUL.search(name) and self.korean:
            return self.ko_dataset.get(ko_key(name))
        return self.kb.dataset(name)

    @staticmethod
    def _find(question: str, surfaces: list) -> list:
        """질문에 나온 대상 id를 나온 순서로."""
        hits, masked = [], question
        for rx, ident in surfaces:
            for m in rx.finditer(masked):
                hits.append((m.start(), ident))
                masked = masked[:m.start()] + "\0" * (m.end() - m.start()) + masked[m.end():]
        return list(dict.fromkeys(i for _, i in sorted(hits)))

    def methods_in(self, question: str) -> list:
        return self._find(question, self.method_surfaces)

    def datasets_in(self, question: str) -> list:
        return self._find(question, self.dataset_surfaces)


# ---------- 질문에서 지표와 방향 읽기 ----------

NUMBER = {"1": 1, "5": 5, "10": 10, "한": 1, "하나": 1, "다섯": 5, "열": 10}
N = r"(10|5|1|다섯|열|한|하나)(?!\d)"


def stated_metric(question: str):
    """질문이 말한 지표. 말하지 않았으면 None(모델의 값을 둡니다)."""
    for rx in (r"(?:R|recall)\s*(?:@|at)?\s*(10|5|1)(?!\d)",
               rf"(?:상위|top|톱)\s*-?\s*{N}",
               rf"{N}\s*(?:번째)?\s*(?:개|건|위|순위|등|손가락)\s*(?:순위)?\s*(?:를|을)?\s*(?:안|까지|이내|권|내놓|뽑)"):
        found = {NUMBER[x] for x in re.findall(rx, question, re.I)}
        if len(found) == 1:
            return f"R@{found.pop()}"
    if re.search(r"단번에|한\s*번에|첫\s*(?:번째|줄|순위)|1\s*순위|최상위", question):
        return "R@1"
    return None


V = r"(?:영상|비디오|동영상|화면|장면)"
T = r"(?:문장|캡션|글|자막|설명|텍스트|말)"
VIDEO_QUERY = (rf"{V}[^,.?]{{0,10}}(?:질의|쿼리|입력)", rf"(?:질의|쿼리|입력)(?:가|는)\s*{V}",
               rf"{V}(?:만)?\s*(?:을|를)?\s*(?:보고|보여|주고|넣)",
               rf"{V}(?:에서|으로|로)?\s*(?:→|->)?\s*{T}", rf"{V}(?:에서|으로|로)[^,.?]{{0,12}}{T}")
TEXT_QUERY = (rf"{T}[^,.?]{{0,6}}(?:질의|쿼리|입력)", rf"{T}(?:만)?\s*(?:한 줄)?\s*(?:을|를)?\s*(?:보고|주고|넣|치)",
              rf"{T}(?:문)?(?:에서|으로|로)[^.?]{{0,16}}{V}", rf"{T}[^,.?]{{0,10}}맞는\s*{V}")


def stated_direction(question: str):
    """질문이 말한 검색 방향. 말하지 않았거나 두 방향이 함께 잡히면 None."""
    explicit = verifier.asked_direction(question)
    if explicit == "video-to-text":
        return explicit
    if re.search(r"text[\s-]*to[\s-]*video|t2v|텍스트\s*[-→]?\s*(?:to\s*)?비디오|텍스트에서\s*비디오", question, re.I):
        return "text-to-video" if explicit else None
    v2t = any(re.search(rx, question) for rx in VIDEO_QUERY)
    t2v = any(re.search(rx, question) for rx in TEXT_QUERY)
    if v2t == t2v:
        return None
    return "video-to-text" if v2t else "text-to-video"


# ---------- 코드 보정 ----------

def correct(linker: Linker, intent: str, question: str, plan: dict) -> dict:
    """모델의 질의에서 코드가 더 확실히 아는 칸을 덮어씁니다. 이름은 질문에서 찾은 것으로, 지표와 방향은 질문이 말한 것만."""
    p = dict(plan)
    found = linker.methods_in(question)
    label = lambda mid: linker.kb.kb["methods"][mid]["label"]
    if found:
        if linker.method(p.get("method")) not in found:
            p["method"] = label(found[0])
        other = linker.method(p.get("other_method"))
        if other and (other not in found or other == linker.method(p["method"])):
            p["other_method"] = None
    if intent == "comparison":
        if len(found) == 2 and re.search(r"(?:랑|과|와)\s|중|비교|견", question):
            p.update(tool="results", method=label(found[0]), other_method=label(found[1]))
        datasets = linker.datasets_in(question)
        if len(datasets) == 1:
            p["dataset"] = linker.kb.kb["datasets"][datasets[0]][0]
        p["metric"] = stated_metric(question) or p.get("metric")
        p["direction"] = stated_direction(question) or p.get("direction")
    return p

"""질문에서 코드가 읽는 것: 지표, 검색 방향, 방법과 데이터셋 이름(한글 표기 포함).

코드 보정(correct)과 Verifier의 질의 검사가 같은 판독을 씁니다. 규칙은 5단계의 dev 질문에서 왔습니다(docs/RESULTS.md 5단계).
이름 잇기에 필요한 것은 지식 베이스의 이름 표뿐이라, 에이전트는 MCP 리소스(kb://methods, kb://datasets)로 받아 만듭니다.
"""
import difflib
import json
import re
import unicodedata

from . import names
from .kbdefs import METRICS, RANK_METRICS, ROOT

ALIASES = ROOT / "data" / "aliases_ko.json"
HANGUL = re.compile("[가-힣]")
METRIC_LIKE = re.compile(r"(?:top|recall|r)\s*[-@]?\s*\d+", re.I)
FUZZY_MIN_SYLLABLES = 3   # 짧은 이름(클립)은 비슷한 낱말이 많아 글자 그대로만 찾습니다.
FUZZY_RATIO = 0.82        # 자모로 풀어 견준 비율. 엑스풀/액스풀 0.875, 디디모/디데모 0.83, 베이텍스/베이스 0.80


def ko_key(text: str) -> str:
    return re.sub(r"[\s\-_]", "", (text or "").lower())


def jamo(text: str) -> str:
    return unicodedata.normalize("NFD", text)


# ---------- 지표와 방향 ----------

NUMBER = {"1": 1, "5": 5, "10": 10, "한": 1, "하나": 1, "다섯": 5, "열": 10}
N = r"(10|5|1|다섯|열|한|하나)(?!\d)"
# 지표나 순위를 말했을 수 있는 낱말. 하나도 없으면 질문은 지표를 말하지 않은 것입니다(R@1).
RANK_WORDS = r"R\s*@|recall|top|톱|상위|개|위|순위|등|번|첫|맨|다섯|열|하나|한\s*방|손가락"


def stated_metric(question: str):
    """질문이 말한 지표. 읽지 못하면 None."""
    explicit = {x for x in re.findall(r"(?:R|recall)\s*(?:@|at)?\s*(10|5|1)(?!\d)", question, re.I)}
    if explicit:
        return f"R@{explicit.pop()}" if len(explicit) == 1 else None
    for rx in (rf"(?:상위|top|톱)\s*-?\s*{N}",
               rf"{N}\s*(?:번째)?\s*(?:개|건|위|순위|등|손가락)\s*(?:순위)?\s*(?:를|을)?\s*(?:안|까지|이내|권|내놓|뽑)"):
        found = {NUMBER[x] for x in re.findall(rx, question, re.I)}
        if len(found) == 1:
            return f"R@{found.pop()}"
    if re.search(r"단번에|한\s*번에|첫\s*(?:번째|줄|순위)|1\s*순위|최상위", question):
        return "R@1"
    return None


def expected_metric(question: str):
    """질의가 써야 하는 지표. 말했으면 그것, 지표를 말하는 낱말이 없으면 R@1, 알 수 없으면 None(검사하지 않음)."""
    rank, first = asked_rank(question)
    return rank if first else stated_metric(question) or (None if re.search(RANK_WORDS, question, re.I) else "R@1")


# R@K가 아닌 지표. MdR, MnR은 결과 표에 있고(일부 논문만), 나머지는 없습니다.
# 'accuracy'나 '정확도'는 성능을 두루 뜻하는 말로도 써서 넣지 않았습니다.
RECALL_AT = re.compile(r"(?<![A-Za-z])(?:R\s*(?:@|at\s)|(?:recall|리콜)\s*(?:@|at\s)?)\s*(\d+(?:\s*/\s*\d+)*)(?![A-Za-z\d])", re.I)
TOP_ACCURACY = re.compile(r"(?<![A-Za-z])(?:top|톱)\s*-?\s*(\d+)\s*(?:정확도|적중률|accuracy)", re.I)
PRECISION_HIT = re.compile(r"(?<![A-Za-z])(precision|hits?|p)\s*@\s*(\d+)", re.I)
OTHER_METRICS = (
    ("MdR", r"(?i:(?<![A-Za-z])(?:MdR|MedR|median\s*rank)(?![A-Za-z]))|중앙값|중간\s*순위"),
    ("MnR", r"(?i:(?<![A-Za-z])(?:MnR|MeanR|mean\s*rank)(?![A-Za-z]))|평균\s*(?:검색\s*)?(?:순위|랭크)|순위\s*평균"),
    ("Rsum", r"(?i:(?<![A-Za-z])(?:R[\s\-@]?sum|sum[\s\-]?R)(?![A-Za-z]))|(?i:recall|리콜)\s*(?:의\s*)?합"),
    ("mAP", r"(?<![A-Za-z])(?:mAP|MAP)(?![A-Za-z])|(?i:mean\s*average\s*precision)|평균\s*정밀도"),
    ("nDCG", r"(?i:(?<![A-Za-z])n?DCG(?![A-Za-z]))"),
    ("MRR", r"(?i:(?<![A-Za-z])MRR(?![A-Za-z]))|(?i:mean\s*reciprocal\s*rank)"),
    ("기하 평균", r"기하\s*평균|(?i:geometric\s*mean)"))
IN_TABLE = METRICS + RANK_METRICS


def metrics_in(question: str) -> tuple:
    """질문이 이름을 말한 지표를 (결과 표에 있는 것, 없는 것)으로 나눕니다.
    'MdR 상위 5개'의 5를 R@5로 읽지 않도록, 풀어 쓴 표현(stated_metric)은 보지 않습니다."""
    found = [f"R@{int(k)}" for m in RECALL_AT.finditer(question) for k in re.findall(r"\d+", m.group(1))]
    found += [f"R@{int(m.group(1))}" for m in TOP_ACCURACY.finditer(question)]
    found += [f"{'Hit' if m.group(1).lower().startswith('h') else 'Precision'}@{int(m.group(2))}"
              for m in PRECISION_HIT.finditer(question)]
    found += [name for name, rx in OTHER_METRICS if re.search(rx, question)]
    found = list(dict.fromkeys(found))
    return [m for m in found if m in IN_TABLE], [m for m in found if m not in IN_TABLE]


def asked_rank(question: str) -> tuple:
    """(질문이 말한 MdR 또는 MnR, 그것으로 순위를 매기는가). 말하지 않았으면 (None, False).
    R@K와 함께 물었으면 먼저 말한 지표로 순위를 매깁니다: 'R@1이 가장 높은 방법의 MdR은?'은 R@1로 매깁니다."""
    at = {name: m.start() for name, rx in OTHER_METRICS if name in RANK_METRICS for m in [re.search(rx, question)] if m}
    if not at:
        return None, False
    rank = min(at, key=at.get)
    recall = [m.start() for rx in (RECALL_AT, TOP_ACCURACY) for m in [rx.search(question)] if m]
    return rank, not recall or at[rank] < min(recall)


ASKS_WHY = r"왜|어떻게|이유|원리|설명|무슨\s*뜻|의미|정의|계산"


def asks_rank_value(catalog, question: str) -> bool:
    """아는 방법이나 데이터셋의 MdR, MnR을 묻는가. 'MnR이 무슨 뜻이야?' 같은 설명 질문은 아닙니다."""
    return bool(asked_rank(question)[0] and not re.search(ASKS_WHY, question)
                and (catalog.datasets_in(question) or catalog.methods_in(question)))


def no_value_text(metric: str) -> str:
    """물은 MdR, MnR 값이 결과 표에 없을 때의 답. 모델에 맡기면 위키의 다른 지표를 대신 냈습니다."""
    return (f"결과 표에 이 질문의 조건에 맞는 {metric} 값이 없어 답할 수 없습니다. {metric}은 일부 논문만 보고합니다."
            f" 이 지표 대신 {', '.join(METRICS)} 중 하나로 다시 물어 주세요.")


def rank_note(metric: str, coverage) -> str:
    """MdR, MnR으로 답할 때 답 앞에 붙이는 한 줄. coverage는 kb_ask.coverage_in의 (보고한 논문 수, 전체)입니다."""
    text = f"참고: {metric}은 정답이 나온 순위라 낮을수록 좋습니다."
    if coverage:
        text += f" 이 데이터셋의 결과가 있는 논문 {coverage[1]}편 중 {coverage[0]}편만 {metric} 값이 있고, 나머지는 순위에 없습니다."
    return text


def missing_metric_text(question: str, missing: list) -> str:
    """없는 지표만 물은 질문의 답. 코드가 고정된 문장으로 만듭니다(모델이 만들지 않음)."""
    example = "MSR-VTT에서 R@1이 가장 높은 방법은?"
    hits = list(RECALL_AT.finditer(question))
    if len(missing) == 1 and len(hits) == 1 and "/" not in hits[0].group(1):  # R@K는 숫자만 바꾸면 뜻이 그대로입니다.
        tail = question[hits[0].end():]
        for a, b in (("가", "이"), ("는", "은"), ("를", "을"), ("와", "과")):
            tail = re.sub(rf"^{a}(?=[\s?]|$)", b, tail)
        example = question[:hits[0].start()] + "R@1" + tail
    return (f"비교에 쓰는 결과 표에는 {', '.join(IN_TABLE)}만 있어 {', '.join(missing)} 기준으로는 답할 수 없습니다."
            f' 이 중 하나로 다시 물어 주세요. 예: "{example}"')


def missing_metric_note(missing: list) -> str:
    """있는 지표와 함께 물은 질문의 답에 붙이는 한 줄."""
    return (f"참고: 비교에 쓰는 결과 표에는 {', '.join(IN_TABLE)}만 있어 {', '.join(missing)} 기준의 순위나 비교는 확인할 수 없습니다.")


V = r"(?:영상|비디오|동영상|화면|장면)"
T = r"(?:문장|캡션|글|자막|설명|텍스트|말)"
VIDEO_QUERY = (rf"{V}[^,.?]{{0,10}}(?:질의|쿼리|입력)", rf"(?:질의|쿼리|입력)(?:가|는)\s*{V}",
               rf"{V}(?:만)?\s*(?:을|를)?\s*(?:보고|보여|주고|넣)",
               rf"{V}(?:에서|으로|로)?\s*(?:→|->)?\s*{T}", rf"{V}(?:에서|으로|로)[^,.?]{{0,12}}{T}")
TEXT_QUERY = (rf"{T}[^,.?]{{0,6}}(?:질의|쿼리|입력)", rf"{T}(?:만)?\s*(?:한 줄)?\s*(?:을|를)?\s*(?:보고|주고|넣|치)",
              rf"{T}(?:문)?(?:에서|으로|로)[^.?]{{0,16}}{V}", rf"{T}[^,.?]{{0,10}}맞는\s*{V}")
V2T_EXPLICIT = r"video[\s-]*to[\s-]*text|v2t|비디오\s*[-→]?\s*(?:to\s*)?텍스트|비디오에서\s*텍스트"
T2V_EXPLICIT = r"text[\s-]*to[\s-]*video|t2v|텍스트\s*[-→]?\s*(?:to\s*)?비디오|텍스트에서\s*비디오"


def stated_direction(question: str):
    """질문이 말한 검색 방향. 말하지 않았거나 두 방향이 함께 잡히면 None."""
    v2t, t2v = (bool(re.search(rx, question, re.I)) for rx in (V2T_EXPLICIT, T2V_EXPLICIT))
    if not (v2t or t2v):
        v2t = any(re.search(rx, question) for rx in VIDEO_QUERY)
        t2v = any(re.search(rx, question) for rx in TEXT_QUERY)
    if v2t == t2v:
        return None
    return "video-to-text" if v2t else "text-to-video"


def expected_direction(question: str):
    """질의가 써야 하는 방향. 말했으면 그것, 영상이나 글을 말하는 낱말이 없으면 text-to-video, 알 수 없으면 None."""
    stated = stated_direction(question)
    mentions = re.search(rf"{V}|{T}|질의|쿼리|입력|v2t|t2v|video|text", question, re.I)
    return stated or (None if mentions else "text-to-video")


# ---------- 이름 ----------

def pattern(surface: str) -> re.Pattern:
    """질문에서 이름을 찾는 정규식. 띄어쓰기와 -는 무시합니다. 짧은 영어 이름(CE, PO 등)은 대소문자를 가립니다.
    한글 이름은 낱말 첫머리에서만 찾습니다. 그렇지 않으면 '액스클립' 안의 '클립'이 CLIP으로 잡혔습니다."""
    if HANGUL.search(surface):
        return re.compile(r"(?<![가-힣])" + r"[\s\-]*".join(map(re.escape, ko_key(surface))), re.I)
    parts = re.findall(r"[A-Za-z]+|\d+|\+", surface)
    body = r"[\s\-]*".join(map(re.escape, parts))
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9+])", re.I if len(surface) > 4 else 0)


def method_table(kb) -> dict:
    """지식 베이스의 방법 이름 표(MCP kb://methods가 주는 것). alias는 KnowledgeBase.method와 같은 잇기입니다."""
    surfaces = {n: kb.method(n) for m in kb.kb["methods"].values() for n in [m["label"]] + m["aliases"] if len(n) > 1}
    return {"alias": kb.alias, "surfaces": surfaces,
            "labels": {mid: m["label"] for mid, m in kb.kb["methods"].items()},
            "reported": sorted({kb.kb["methods"][r["method"]]["label"] for r in kb.kb["results"]})}


class Catalog:
    """이름 잇기와 질문 속 이름 찾기. korean=False면 한글 별칭표를 쓰지 않고, fuzzy=False면 표의 표기만 찾습니다."""

    def __init__(self, table: dict, datasets: dict, korean: bool = True, fuzzy: bool = True):
        self.alias, self.labels, self.reported = table["alias"], table["labels"], table["reported"]
        self.datasets, self.korean, self.fuzzy = datasets, korean, fuzzy and korean
        self.dataset_alias = {names.key(label): k for k, labels in datasets.items() for label in labels}
        self.dataset_alias.update({k: k for k in datasets})
        ko = json.loads(ALIASES.read_text(encoding="utf-8")) if korean else {"methods": {}, "datasets": {}}
        self.ko_method = {ko_key(a): self._method_id(n) for n, more in ko["methods"].items() if self._method_id(n) for a in more}
        self.ko_dataset = {ko_key(a): self._dataset_id(n) for n, more in ko["datasets"].items() if self._dataset_id(n)
                           for a in more}
        # 추출 때 'Top-5' 같은 지표 표현이 방법 별칭으로 들어갔습니다. 질문에서는 이름으로 찾지 않습니다.
        surfaces = {s: i for s, i in table["surfaces"].items() if not METRIC_LIKE.fullmatch(s.strip())}
        self.method_surfaces = self._surfaces({**surfaces, **self.ko_method})
        self.dataset_surfaces = self._surfaces({**{label: k for k, labels in datasets.items() for label in labels},
                                                **self.ko_dataset})

    @staticmethod
    def _surfaces(table: dict) -> list:
        """긴 이름부터 찾아, CLIP4Clip 안의 CLIP이 따로 잡히지 않게 합니다."""
        return [(pattern(s), i) for s, i in sorted(table.items(), key=lambda kv: -len(kv[0])) if i]

    def _method_id(self, name):
        if not name or not names.key(name):
            return None
        k = names.key(name)
        if k in self.alias:
            return self.alias[k]
        close = difflib.get_close_matches(k, self.alias, n=1, cutoff=0.85)
        return self.alias[close[0]] if close else None

    def _dataset_id(self, name):
        if not name or not names.key(name):
            return None
        k = names.key(name)
        if k in self.dataset_alias:
            return self.dataset_alias[k]
        prefix = [d for d in self.datasets if k.startswith(d) or d.startswith(k)]
        return min(prefix, key=len) if prefix else None

    def _korean(self, name: str, table: dict):
        key = ko_key(name)
        if key in table or not self.fuzzy:
            return table.get(key)
        best = max(((self._similar(a, key), i) for a, i in table.items() if len(a) >= FUZZY_MIN_SYLLABLES),
                   key=lambda x: x[0], default=(0, None))
        return best[1] if best[0] >= FUZZY_RATIO else None

    @staticmethod
    def _similar(a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, jamo(a), jamo(b), autojunk=False).ratio()

    def method(self, name):
        if name and self.korean and HANGUL.search(name):
            return self._korean(name, self.ko_method)
        return self._method_id(name)

    def dataset(self, name):
        if name and self.korean and HANGUL.search(name):
            return self._korean(name, self.ko_dataset)
        return self._dataset_id(name)

    def method_label(self, mid: str) -> str:
        return self.labels[mid]

    def dataset_label(self, key: str) -> str:
        return self.datasets[key][0]

    def _mentions(self, question: str, surfaces: list, table: dict) -> list:
        """질문에 이름이 나온 곳 (시작, 끝, id)를 나온 순서로."""
        hits, masked = [], question
        for rx, ident in surfaces:
            for m in rx.finditer(masked):
                hits.append((m.start(), m.end(), ident))
                masked = masked[:m.start()] + "\0" * (m.end() - m.start()) + masked[m.end():]
        if self.fuzzy:
            hits += self._fuzzy_find(masked, table)
        return sorted(hits)

    def _fuzzy_find(self, masked: str, table: dict) -> list:
        """표의 표기와 자모가 조금 다른 한글 표기(액스풀, 디데모). 이미 찾은 곳은 보지 않습니다.
        낱말 첫머리에서 시작하고 첫 자음이 같아야 합니다. 조건이 없으면 '비디오-텍스트'가 베이텍스로 잡혔습니다."""
        chars = [(i, c.lower()) for i, c in enumerate(masked) if not re.match(r"[\s\-_]", c)]
        text = "".join(c for _, c in chars)
        starts = [n for n, (i, _) in enumerate(chars) if i == 0 or not masked[i - 1].isalnum()]
        aliases = [(a, i) for a, i in table.items() if len(a) >= FUZZY_MIN_SYLLABLES]
        found = []
        for alias, ident in aliases:
            for size in (len(alias) - 1, len(alias), len(alias) + 1):
                for start in starts:
                    window = text[start:start + size]
                    if not (len(window) == size and HANGUL.match(window[0]) and "\0" not in window
                            and jamo(window[0])[0] == jamo(alias[0])[0]):
                        continue
                    ratio = self._similar(alias, window)
                    if ratio >= FUZZY_RATIO:
                        found.append((ratio, start, start + size, ident))
        out, taken = [], set()
        for ratio, start, end, ident in sorted(found, key=lambda x: -x[0]):  # 겹치는 곳은 가장 비슷한 이름만
            if not taken & set(range(start, end)):
                taken |= set(range(start, end))
                out.append((chars[start][0], chars[end - 1][0] + 1, ident))
        return out

    def method_mentions(self, question: str) -> list:
        return self._mentions(question, self.method_surfaces, self.ko_method)

    def methods_in(self, question: str) -> list:
        return list(dict.fromkeys(i for _, _, i in self.method_mentions(question)))

    def datasets_in(self, question: str) -> list:
        return list(dict.fromkeys(i for _, _, i in self._mentions(question, self.dataset_surfaces, self.ko_dataset)))


# ---------- 코드 보정 ----------

# 이름 바로 뒤의 비교 표현: 'X보다', 'X를 ... 넘는/앞선/이기는', 'X 이상'. "그 이름을 넘는 방법"을 묻는 꼴입니다.
EXCEEDS = (r"\s*보다", r"\s*(?:을|를|의)[^?.,]{0,25}?(?:넘|웃도|앞서|앞선|앞지|이기|이겨|상회)", r"\s*이상")
ASKS_METHODS = r"방법|모델|누가|누구|어느|뭐|있[어나지]"
ANY_COMPARISON = r"보다|넘|웃도|앞서|앞선|앞지|이기|이겨|이상|상회"
NOT_ABOVE = r"낮|못|뒤지|뒤처|뒤진|떨어지|작은|밑도|지\s*않"  # '보다 낮은', '넘지 못한': 도구를 바꾸지 않음
NOT_BETTER_RANK = r"높|크[다고]|큰|나쁜|못|뒤지|뒤처|뒤진|떨어지|지\s*않"  # MdR, MnR은 낮을수록 좋음
THAN_THAT = r"그\s*보다"  # 앞에서 말한 방법을 가리킴: 'X와 비교한 논문 중 그보다 높은 방법'


# ---------- 관계의 방향과 단계 (두 단계 질문) ----------

# 이름 바로 뒤의 '비교한 논문', '기준선으로 쓴 방법'처럼 뒤의 낱말을 꾸미는 꼴만 읽습니다. '비교했을 때 더 높은 방법'은 한 단계 질문입니다.
_COMPARED = r"(?:비교|대조|견주|견준|기준선|기준으로|베이스라인|baseline)"
_BASED = r"(?:기반|바탕|토대)"
_MODIFIES = (r"[^,.?]{0,16}?(?:(?<!만)한|했던|하는|된|만든|만들어진|발전시킨|삼은|삼는|둔|쓴|쓰는|넣은|잡은|놓은|사용한|포함한|견준|견주는)\s*(?:다른\s*|여러\s*)?"
             r"(?:논문|연구|방법|모델|기법|것)")
_OBJECT, _WITH, _SUBJECT = r"\s*(?:을|를)", r"\s*(?:과|와|이랑|랑|하고)", r"\s*(?:이|가)"
RELATION_FORMS = (
    ("papers_using_method_as_baseline", re.compile(rf"(?:{_OBJECT}|{_WITH}){{1}}\s*(?:직접\s*|함께\s*|성능을\s*)?{_COMPARED}{_MODIFIES}", re.I)),
    ("methods_built_on_method", re.compile(rf"{_OBJECT}\s*{_BASED}{_MODIFIES}")),
    ("baselines_of_method", re.compile(rf"{_SUBJECT}\s*(?:직접\s*)?{_COMPARED}{_MODIFIES}", re.I)),
    ("bases_of_method", re.compile(rf"{_SUBJECT}\s*{_BASED}{_MODIFIES}")))
JOINED = re.compile(r"\s*(?:과|와|이랑|랑|하고|,|및)\s*$")
ASKS_RESULT = re.compile(r"성능|성적|점수|수치|기록|순위|선두|높|앞서|앞선|\d\s*위|최고")
ASKS_FIRST = re.compile(r"가장|제일|최고|최상|1\s*위|일등|선두|으뜸|상위|베스트|맨\s*위", re.I)


def relation_read(catalog: Catalog, question: str):
    """질문이 이름을 대고 말한 관계 (질의 이름, 방법 id). 읽지 못하거나 두 방법을 함께 말했으면 None(모델이 정함)."""
    spots, found = catalog.method_mentions(question), []
    for n, (start, end, ident) in enumerate(spots):
        tool = next((t for t, rx in RELATION_FORMS if rx.match(question, end)), None)
        if not tool:
            continue
        if n and JOINED.fullmatch(question[spots[n - 1][1]:start]):  # 'A와 B를 (모두) 비교한 논문'
            return None
        found.append((tool, ident))
    return found[0] if len(found) == 1 else None


def two_steps(catalog: Catalog, question: str) -> bool:
    """관계로 찾은 방법들의 결과를 묻는 질문인가: 관계를 읽었고, 데이터셋과 지표(또는 순위나 성능을 묻는 말)가 있음."""
    return bool(relation_read(catalog, question) and catalog.datasets_in(question)
                and (stated_metric(question) or asked_rank(question)[0] or ASKS_RESULT.search(question)))


def asks_every(question: str, plan: dict) -> bool:
    """후보 가운데 1위가 아니라 맞는 방법을 모두 묻는 질문인가."""
    return plan["tool"] == "higher_than" or not ASKS_FIRST.search(question)


def asks_worse(question: str) -> bool:
    """기준보다 나쁜 것을 묻는 말이 있는가."""
    return bool(re.search(NOT_BETTER_RANK if asked_rank(question)[1] else NOT_ABOVE, question))


def exceeded(catalog: Catalog, question: str) -> list:
    """질문이 '이 방법보다 높은 것'을 묻는 방법 id."""
    if not re.search(ASKS_METHODS, question) or asks_worse(question):
        return []
    return list(dict.fromkeys(i for _, end, i in catalog.method_mentions(question)
                              if any(re.match(rx, question[end:]) for rx in EXCEEDS)))


def correct(catalog: Catalog, intent: str, question: str, plan: dict, compare: bool = True,
            narrowed: bool = False) -> dict:
    """모델의 질의에서 코드가 더 확실히 아는 칸을 덮어씁니다. 이름은 질문에서 찾은 것으로, 지표와 방향은 질문이 말한 것만.
    compare=False(섞인 질문의 한 단계)면 두 이름이 있어도 비교 질의로 바꾸지 않습니다.
    narrowed(후보를 좁힌 질의라 best와 higher_than만 있음)면 비교 표현이 있는지로 둘 중 하나를 정합니다."""
    p = dict(plan)
    found = catalog.methods_in(question)
    if found:
        if catalog.method(p.get("method")) not in found and p["tool"] != "best":  # best는 method를 쓰지 않습니다.
            p["method"] = catalog.method_label(found[0])
        other = catalog.method(p.get("other_method"))
        if other and (other not in found or other == catalog.method(p.get("method"))):
            p["other_method"] = None
    if intent == "comparison":
        if compare and len(found) == 2 and re.search(r"(?:랑|과|와)\s|중|비교|견", question):
            p.update(tool="results", method=catalog.method_label(found[0]), other_method=catalog.method_label(found[1]))
        datasets = catalog.datasets_in(question)
        if len(datasets) == 1:
            p["dataset"] = catalog.dataset_label(datasets[0])
        rank, first = asked_rank(question)
        p["metric"] = rank if first else stated_metric(question) or p.get("metric")
        if rank and not first:
            p["ranks"] = True
        p["direction"] = stated_direction(question) or p.get("direction")
        # 새 프롬프트가 'X보다 좋은 방법'에 results를, 둘째 질의의 목록 질문에 higher_than을 고르던 것을 막습니다.
        target = exceeded(catalog, question)
        if (narrowed and not target and len(found) == 1 and re.search(THAN_THAT, question)
                and not asks_worse(question)):
            target = found
        if len(target) == 1 and (narrowed or len(found) == 1):
            p.update(tool="higher_than", method=catalog.method_label(target[0]), other_method=None)
        elif narrowed and p["tool"] == "higher_than" and not re.search(ANY_COMPARISON, question):
            p.update(tool="best", method=None)
    # 지식 베이스는 한글 이름을 모릅니다. 표로 이은 한글 이름은 KB의 이름으로 바꿉니다.
    for field, resolve, label in (("method", catalog.method, catalog.method_label),
                                  ("other_method", catalog.method, catalog.method_label),
                                  ("dataset", catalog.dataset, catalog.dataset_label)):
        name = p.get(field)
        if name and HANGUL.search(name) and resolve(name):
            p[field] = label(resolve(name))
    return p

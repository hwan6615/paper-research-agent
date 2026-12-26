"""두 방법을 비교한 답의 결론을 코드가 계산하고, 답이 말한 결론과 대조합니다(모델 없음).

값은 모델에게 준 행에서 가져오고, 같은 시험 분할에서 두 방법의 가장 좋은 값끼리 견줍니다.
  lack    한쪽의 값이 자료에 없음. 어느 쪽이 높다고 하면 틀림
  winner  같은 분할에 두 값이 있음. 다른 쪽이 높다고 하면 틀림(tie는 동점)
  split   같은 분할의 값이 없거나 분할마다 승자가 다름
승자가 분명한 비교(winner)만 모델이 쓰고 코드가 대조합니다. 나머지는 조회한 값으로 답이 정해지므로 코드가 씁니다(settled).
결론을 읽는 규칙(winner)은 채점(answer_score)도 함께 씁니다. 그래서 규칙이 놓친 결론은 채점도 놓칩니다.
"""
import re
from typing import Optional

from . import kb_ask, names, verifier

SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")
CITE = re.compile(r"\[[^\]]*\]")
HIGH = r"높|좋|우세|나은|나아|나지|낫|앞서|앞선|앞섭|큰|크[다고]|우수|뛰어"
LOW = r"낮|뒤지|뒤처|떨어지|작[은다]|못"
VALUE_WORD = re.compile(r"높|큰|크[다고]|낮|작[은다]")  # 값의 크기를 말하는 낱말. MdR, MnR에서는 뜻이 뒤집힘
POLARITY = re.compile(rf"(?P<high>{HIGH})|(?P<low>{LOW})")
NEGATED = re.compile(r"[가-힣]{0,2}\s*(?:(?:지\s*)?않|것은\s*아니|것은\s*아닙)")
ALONE = re.compile(rf"(?:더|가장|제일)\s*(?:{HIGH})|(?:이|가)\s*(?:높습니다|우세|앞섭|앞서|앞선|낫습|좋습니다|뛰어)")
RANK_ALONE = re.compile(r"(?:더|가장|제일)\s*(?:낮|작[은다]|좋|우세|나은|나아|낫|앞서|앞선|앞섭|우수|뛰어)|(?:이|가)\s*(?:낮습니다|우세|앞섭|앞서|앞선|낫습|좋습니다|뛰어)")
# 한쪽 값이 없는 답에서 1위를 말하는 꼴. '더 높은 값은 47.8', '더 높은지 알 수 없습니다'는 결론이 아님
LONE_CLAIM = re.compile(rf"(?:더\s*|보다[^.]{{0,40}}?)(?:{HIGH}|낮)|(?:이|가)\s*(?:높습니다|우세|앞섭|앞서|앞선|낫습|좋습니다|뛰어)")
NOT_CLAIM = re.compile(r"[가-힣]{0,2}\s*(?:값|수치|점수|성능|설정|결과|R@\d+)(?:\s*값)?\s*(?:은|는|인|으로|이\s|\()|[가-힣\s]{0,18}?(?:없|않|모르|모릅|어렵|는지|은지|한지)")
SETTING = re.compile(r"설정|백본|backbone|(?<![A-Za-z])ViT|버전", re.I)
TIE = re.compile(r"동일|동점|동등|같(?:은|습|다)|tie\b|equal", re.I)
SAYS_SPLIT = re.compile(r"분할|split|zero[\s\-]?shot", re.I)
ROLES = ("the first asked method", "the second asked method")
BY_CODE = "조회한 값을 코드가 비교해 적었습니다."
WRITTEN = "모델이 쓴 결론이 자료의 값과 맞지 않아, 조회한 값을 코드가 비교해 적었습니다."
WRITTEN_UNCHECKED = "모델이 쓴 답의 근거를 확인하지 못해, 조회한 값을 코드가 비교해 적었습니다."


def clean(text: str) -> str:
    text = CITE.sub(" ", text).replace("*", "")
    return re.sub(r"(?<=\w)\+(?=[A-Za-z])", " +", text)  # 'CAMoE+DSL'처럼 설정이 붙은 이름도 CAMoE로 읽음


# ---------- 답이 말한 결론 ----------

def winner(mentions, text: str, a: str, b: str, metric: str = "R@1"):
    """답이 더 좋다고 한 방법(a나 b). 여러 번 말했으면 마지막 결론, 말하지 않았으면 None.
    mentions(문장)은 [(시작, 끝, 방법)]을 냅니다."""
    claim = None
    for s in SENTENCE.split(text):
        at = [x for x in mentions(s) if x[2] in (a, b)]
        if at:
            claim = _claim(s, at, a, b, metric in kb_ask.RANK_METRICS) or claim
    return claim


def _claim(s: str, at: list, a: str, b: str, ranked: bool):
    other = {a: b, b: a}
    found = None
    for m in re.finditer("보다", s):  # 'X보다 ... 높다': X의 상대가 승자
        before = [x for x in at if x[1] <= m.start()]
        word = POLARITY.search(s, m.end())
        if before and word:
            high = bool(word["high"]) != bool(NEGATED.match(s, word.end()))
            if ranked and VALUE_WORD.match(word[0]):
                high = not high
            found = other[before[-1][2]] if high else before[-1][2]
    if found:
        return found
    for m in re.finditer(r"(higher|better|greater|lower|worse)\b[^.]*?\bthan\b", s, re.I):
        before, after = [x for x in at if x[1] <= m.start()], [x for x in at if x[0] >= m.end()]
        if before and after and before[-1][2] != after[0][2]:
            word = m[1].lower()
            good = word in (("lower", "better") if ranked else ("higher", "better", "greater"))
            found = before[-1][2] if good else after[0][2]
    if found:
        return found
    if len(at) >= 2 and at[0][2] != at[1][2] and re.search(r"[<>]", s[at[0][1]:at[1][0]]):
        return at[0][2] if (">" in s[at[0][1]:at[1][0]]) != ranked else at[1][2]
    m = re.search(r"lowest" if ranked else r"highest", s, re.I)
    if m:
        after = [x for x in at if x[0] >= m.end()]
        return (after or at)[-1][2]
    for m in (RANK_ALONE if ranked else ALONE).finditer(s):
        before = [x for x in at if x[1] <= m.start() + 1]
        modified = [x for x in at if re.fullmatch(r"[은운난]?\s*", s[m.end():x[0]]) and x[0] >= m.end()]  # '가장 높은 X'
        found = (modified or before[-1:] or at)[0][2]
    return found


def lone_claim(text: str, lacking: list) -> bool:
    """한쪽 값이 없는데 어느 쪽이 높다고 했는가. lacking은 값이 없는 방법의 이름들."""
    for s in SENTENCE.split(text):
        if SETTING.search(s) and not any(names.key(n) in names.key(s) for n in lacking):
            continue  # 한 방법의 설정끼리 견준 문장
        if any(not NOT_CLAIM.match(s, m.end()) for m in LONE_CLAIM.finditer(s)):
            return True
    return False


# ---------- 코드가 계산한 결론 ----------

def outcome(plan: dict, rows: list, absent: list = (), catalog=None) -> Optional[dict]:
    """{'kind', 'metric', 'best': {이름: [(분할, 번호, 행)]}, 'lack', 'winner'}. 두 방법의 비교가 아니면 None.
    absent는 질문에 있지만 자료에 없는 이름(질의에서 이미 제외한 것)."""
    if plan.get("tool") != "results" or not plan.get("dataset") or not plan.get("method"):
        return None
    metric, two = plan["metric"], bool(plan.get("other_method"))
    if not two and len(absent) != 1:
        return None
    sides = [plan["method"], plan["other_method"] if two else absent[0]]
    if catalog and any(catalog.dataset(n) for n in sides):
        return None  # 모델이 방법 칸에 데이터셋을 적은 질의
    best = {n: {} for n in sides}
    for n, r in enumerate(rows, 1):
        if r.get(metric) is None or r.get("direction") != plan["direction"]:
            continue
        if two and r.get("role") not in ROLES:
            return None  # 두 이름이 같은 방법이라 한 방법으로 조회한 경우
        side = sides[ROLES.index(r["role"])] if two else sides[0]
        g = r.get("split_group")
        if g not in best[side] or kb_ask.score(r, metric) > kb_ask.score(best[side][g][1], metric):
            best[side][g] = (n, r)
    out = {"metric": metric, "sides": sides, "best": best, "winner": None, "lack": [n for n in sides if not best[n]]}
    if out["lack"]:
        return {**out, "kind": "lack"}
    a, b = sides
    shared = [g for g in best[a] if g in best[b] and g != kb_ask.NOT_STATED]
    won = set()
    for g in shared:
        x, y = (kb_ask.score(best[n][g][1], metric) for n in sides)
        won.add(a if x > y else b if y > x else "tie")
    if len(won) != 1:
        return {**out, "kind": "split", "shared": shared}
    side = won.pop()
    return {**out, "kind": "tie" if side == "tie" else "winner", "winner": None if side == "tie" else side, "shared": shared}


def _mentions(catalog, o: dict):
    """문장 속의 두 방법. CLIP처럼 이름 하나가 다른 논문의 결과로 이어지는 방법은 행의 논문으로도 맞춥니다."""
    ids = {}
    for side in o["sides"]:
        rows = [r for _, r in o["best"][side].values()]
        for name in [side] + [kb_ask.PAPER_SUFFIX.sub("", r["method"]) for r in rows]:
            if catalog.method(name):
                ids.setdefault(catalog.method(name), side)
    return lambda s: [(i, j, ids[m]) for i, j, m in catalog.method_mentions(s) if m in ids]


def problem(catalog, o: Optional[dict], body: str) -> str:
    """답의 결론이 계산과 다르면 모델에게 돌려줄 말, 맞으면 빈 글."""
    if not o:
        return ""
    text = clean(body)
    if o["kind"] == "lack":
        if not lone_claim(text, o["lack"]) or all(_wiki_value(body, n, next(x for x in o["sides"] if x != n)) for n in o["lack"]):
            return ""
        have = [n for n in o["sides"] if n not in o["lack"]]
        return (f"The knowledge base has no {o['metric']} value of {' or '.join(o['lack'])} for this question, so nobody can say which "
                "is higher. Do not name a winner. Say that they cannot be compared because that value is missing"
                + (f", and give the value of {have[0]} with its id." if have else "."))
    said = winner(_mentions(catalog, o), text, *o["sides"], o["metric"])
    if said is None or said == o["winner"] or o["kind"] == "tie" and TIE.search(text):
        return ""
    if o["kind"] == "split":  # 분할이 달라도, 높다고 한 쪽의 값이 모두 상대보다 낮으면 틀린 말
        score = lambda n: [kb_ask.score(r, o["metric"]) for _, r in o["best"][n].values()]
        low = next(n for n in o["sides"] if n != said)
        if max(score(said)) >= min(score(low)):
            return ""
        return (f"The answer says {said} is better, but its values are worse than those of {low}: {facts(o)}. Their test splits differ or "
                "are not stated, so do not name a winner. Give both values with ids and say that they are not directly comparable.")
    if o["kind"] == "tie":
        return f"Code compared the best values on the same test split and they are equal: {facts(o)}. Say that they tie."
    return (f"The conclusion is wrong. Code compared the best values on the same test split: {facts(o)}. So {o['winner']} is "
            f"better{' (lower is better)' if o['metric'] in kb_ask.RANK_METRICS else ''}. State this conclusion with both values and ids.")


def _wiki_value(body: str, name: str, other: str) -> bool:
    """값이 없다고 본 방법의 수치를 위키를 근거로 말했는가. 그래프에 없는 값이 위키에는 있을 수 있어 지적하지 않습니다."""
    return any(re.search(r"\d\.\d", CITE.sub("", part.split(other)[0])) and "[W" in part
               for s in SENTENCE.split(body) for part in s.split(name)[1:])


def facts(o: dict) -> str:
    return "; ".join(f"{n} {float(r[o['metric']])} [{i}]" for n in o["sides"] for g, (i, r) in o["best"][n].items()
                     if o["kind"] == "split" or g in o["shared"])


def split_note(catalog, o: Optional[dict], body: str) -> str:
    """분할이 달라 견줄 수 없는데 결론을 말하고 분할은 말하지 않은 답에 붙이는 안내."""
    if not o or o["kind"] != "split" or SAYS_SPLIT.search(body) or not winner(_mentions(catalog, o), clean(body), *o["sides"], o["metric"]):
        return ""
    if o["shared"]:
        return "참고: 테스트 분할에 따라 어느 쪽이 좋은지가 달라집니다."
    groups = "; ".join(f"{n}: {', '.join('분할이 적혀 있지 않음' if g == kb_ask.NOT_STATED else g or '논문의 표준 분할' for g in o['best'][n])}"
                       for n in o["sides"])
    return f"참고: 두 방법의 결과는 테스트 분할이 다르거나 적혀 있지 않아 직접 비교할 수 없습니다({groups})."


# 정해진 형식의 답으로는 부족한 질문. 모델이 씁니다
ASKS_MORE = re.compile(r"왜|이유|설명|방식|구조|원리|차이점|양방향|분할|split|zero[\s\-]?shot|제로\s?샷|1k|full", re.I)
METRIC = re.compile(r"R\s*@\s*\d+|MdR|MnR|Rsum", re.I)


def settled(catalog, o: Optional[dict], question: str) -> bool:
    """모델 없이 답이 정해지는 비교인가: 한쪽 값이 없거나, 동점이거나, 분할이 달라 견줄 수 없음."""
    if not o or o["kind"] == "winner" or ASKS_MORE.search(question):
        return False
    metrics = {re.sub(r"\s", "", m).lower() for m in METRIC.findall(question)}
    return (len(metrics) < 2 and len(set(catalog.methods_in(question))) < 3
            and len(verifier.datasets_in(question, catalog.datasets)) < 2)


def written(o: dict, given: list, pages: dict, notice: str = WRITTEN) -> tuple:
    """비교한 답을 코드가 씁니다. (근거를 붙인 답, 인용 점검)"""
    metric = o["metric"]
    if o["kind"] == "lack":
        head = f"{', '.join(o['lack'])}의 {metric} 값이 결과 표에 없어 두 방법을 비교할 수 없습니다."
    elif o["kind"] == "split" and o["shared"]:
        head = "테스트 분할에 따라 어느 쪽이 좋은지가 달라집니다."
    elif o["kind"] == "split":
        head = "두 방법의 결과는 테스트 분할이 다르거나 적혀 있지 않아 직접 비교할 수 없습니다."
    elif o["kind"] == "tie":
        head = f"같은 테스트 분할의 가장 좋은 {metric} 값이 서로 같습니다."
    else:
        head = (f"같은 테스트 분할의 가장 좋은 {metric} 값으로 비교하면 {o['winner']} 쪽이 "
                + ("더 좋습니다(낮을수록 좋음)." if metric in kb_ask.RANK_METRICS else "더 높습니다."))
    keep = lambda g: o["kind"] in ("lack", "split") or g in o["shared"]
    about = lambda g, r: ", ".join(x for x in ("분할 표기 없음" if g == kb_ask.NOT_STATED else g, re.sub(r"[{}]", "", r.get("setting") or "")) if x)
    lines = [f"- {n}: {metric} {float(r[metric])}" + (f" ({about(g, r)})" if about(g, r) else "") + f" [{i}]"
             for n in o["sides"] for g, (i, r) in o["best"][n].items() if keep(g)]
    return kb_ask.attach_sources("\n".join([notice, "", head, *lines]), given, pages)

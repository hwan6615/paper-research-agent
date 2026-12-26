"""답의 결론과 수치를 정답 행과 대조해 맞음/틀림으로 채점합니다(모델 없음).

agent_eval.score는 답이 인용한 방법만 봅니다. 그래서 "A가 B보다 높다"를 거꾸로 써도 만점이 나오고, 맞은 답도 진 쪽을 함께
인용하면 깎였습니다. 여기서는 세 종류의 질문을 답의 글로 채점합니다. 나머지 질문은 agent_eval의 F1을 그대로 씁니다.

유효한 값: 물은 데이터셋, 지표, 검색 방향에서 그 방법의 결과 행에 있는 값(설정은 무엇이든).
  value    방법 하나의 값. 유효한 값을 하나 이상 말하면 맞음. 그래프에 값이 없으면 수치 없이 없다고 해야 맞음
  compare  두 방법 비교. 정답은 각 방법의 가장 좋은 값끼리 견준 승자. 유효하지 않은 수치가 있으면 틀림. 결론을 말했으면 그 결론이
           맞아야 하고, 말하지 않았으면 두 방법의 가장 좋은 값이 모두 있어야 맞음. 한쪽 값이 그래프에 없으면, 있는 쪽의 유효한 값을
           말하고 없는 쪽을 승자로 하지 않아야 맞음
  top      1위 묻기(best와 여러 단계의 top). 1위로 내세운 방법이 정답이고 그 값이 유효하면 맞음. 2위 이하를 함께 적어도 됨
답이 있는 질문에 모른다고 하면 틀림입니다.
"""
import re

from . import agent_eval as ev, kb_ask, reading, verifier

KINDS = ("value", "compare", "top")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")
CITE = re.compile(r"\[[^\]]*\]")
HIGH = r"높|좋|우세|나은|나아|나지|낫|앞서|앞선|큰|크[다고]|우수|뛰어"
LOW = r"낮|뒤지|뒤처|떨어지|작[은다]|못"
POLARITY = re.compile(rf"(?P<high>{HIGH})|(?P<low>{LOW})")
NEGATED = re.compile(r"[가-힣]{0,2}\s*(?:(?:지\s*)?않|것은\s*아니|것은\s*아닙)")
ALONE = re.compile(rf"(?:더|가장|제일)\s*(?:{HIGH})|(?:이|가)\s*(?:높습니다|우세)")
TOP = re.compile(r"가장|1\s*위|최고|제일|선두|highest|\bbest\b", re.I)
NEXT = re.compile(r"다음|2\s*위|second|이어서", re.I)
TIE = re.compile(r"동일|동점|동등|같(?:은|습|다)|tie\b|equal", re.I)
ABSENT = re.compile(r"없|않|모릅|not |no ", re.I)


def question_of(entry: dict):
    """(종류, 질의의 데이터셋/지표/방향). 이 채점이 다루지 않는 질문이면 None."""
    steps, p = entry.get("gold_steps"), entry.get("gold_plan")
    if steps:
        return ("top", steps[-1]) if steps[-1].get("op") == "top" else None
    if p["tool"] == "best":
        return "top", p
    if p["tool"] == "results":
        return ("compare" if p.get("other_method") else "value"), p
    return None


class Scorer:
    def __init__(self, kb: kb_ask.KnowledgeBase):
        self.kb = kb
        self.catalog = reading.Catalog(reading.method_table(kb), kb.kb["datasets"])

    def values(self, mid: str, q: dict) -> set:
        rows = self.kb.results(self.kb.reported_by(mid), self.kb.dataset(q["dataset"]), q.get("direction", "text-to-video"),
                               ranks=q["metric"] in kb_ask.RANK_METRICS)
        return {float(r[q["metric"]]) for r in rows if r.get(q["metric"]) is not None}

    def score(self, entry: dict, answer: str) -> dict:
        """{'kind', 'ok', 'why'}. value는 가장 좋은 값을 말했는지(best_given)도 냅니다."""
        kind, q = question_of(entry)
        text = CITE.sub(" ", verifier.model_body(answer or "").replace(verifier.SALVAGE_NOTICE, "")).replace("*", "")
        text = re.sub(r"(?<=\w)\+(?=[A-Za-z])", " +", text)  # 'CAMoE+DSL'처럼 설정이 붙은 이름도 CAMoE로 읽음
        if not text.strip():
            return {"kind": kind, "ok": False, "why": "답이 비었음"}
        return {"kind": kind, **getattr(self, f"_{kind}")(entry, q, text)}

    def _best(self, values: set, q: dict) -> float:
        return min(values) if q["metric"] in kb_ask.RANK_METRICS else max(values)

    def _value(self, entry, q, text):
        have, said = self.values(self.kb.method(q["method"]), q), kb_ask.numbers_in(text)
        if not have:
            ok = not said and bool(ABSENT.search(text))
            return {"ok": ok, "best_given": ok, "why": "그래프에 값이 없는 질문"}
        return {"ok": bool(have & said), "best_given": self._best(have, q) in said,
                "why": "유효한 값을 말함" if have & said else "유효한 값이 없음"}

    def _compare(self, entry, q, text):
        a, b = self.kb.method(q["method"]), self.kb.method(q["other_method"])
        have, said = {m: self.values(m, q) for m in (a, b)}, kb_ask.numbers_in(text)
        gaps = {round(abs(x - y), 1) for x in have[a] for y in have[b]}
        odd = sorted(said - have[a] - have[b] - gaps)
        if odd:
            return {"ok": False, "why": f"유효하지 않은 수치 {odd[:3]}"}
        claim = self.winner(text, a, b)
        known = [m for m in (a, b) if have[m]]
        if len(known) < 2:
            if not known:
                return {"ok": not said and claim is None, "why": "두 값이 모두 없는 질문"}
            if claim not in (None, known[0]):
                return {"ok": False, "why": "값이 없는 쪽을 승자로 함"}
            return {"ok": bool(have[known[0]] & said), "why": "있는 쪽의 값"}
        best = {m: self._best(have[m], q) for m in (a, b)}
        both = set(best.values()) <= said
        if best[a] == best[b]:
            ok = both and (claim is None or bool(TIE.search(text)))
            return {"ok": ok, "why": "동점인 질문"}
        better = (min if q["metric"] in kb_ask.RANK_METRICS else max)((a, b), key=best.get)
        if claim is None:
            return {"ok": both, "why": "결론 없이 값만" if both else "결론도 두 최고값도 없음"}
        return {"ok": claim == better, "why": "결론이 맞음" if claim == better else "결론이 틀림"}

    def winner(self, text: str, a: str, b: str):
        """답이 더 좋다고 한 방법. 여러 번 말했으면 마지막 결론. 말하지 않았으면 None."""
        claim = None
        for s in SENTENCE.split(text):
            at = [(i, j, m) for i, j, m in self.catalog.method_mentions(s) if m in (a, b)]
            if at:
                claim = self._claim(s, at, a, b) or claim
        return claim

    @staticmethod
    def _claim(s: str, at: list, a: str, b: str):
        other = {a: b, b: a}
        found = None
        for m in re.finditer("보다", s):  # 'X보다 ... 높다': X의 상대가 승자
            before = [x for x in at if x[1] <= m.start()]
            word = POLARITY.search(s, m.end())
            if before and word:
                high = bool(word["high"]) != bool(NEGATED.match(s, word.end()))
                found = other[before[-1][2]] if high else before[-1][2]
        if found:
            return found
        for m in re.finditer(r"(higher|better|greater|lower|worse)\b[^.]*?\bthan\b", s, re.I):
            before, after = [x for x in at if x[1] <= m.start()], [x for x in at if x[0] >= m.end()]
            if before and after and before[-1][2] != after[0][2]:
                found = before[-1][2] if m[1].lower() in ("higher", "better", "greater") else after[0][2]
        if found:
            return found
        if len(at) >= 2 and at[0][2] != at[1][2] and re.search(r"[<>]", s[at[0][1]:at[1][0]]):
            return at[0][2] if ">" in s[at[0][1]:at[1][0]] else at[1][2]
        m = re.search(r"highest", s, re.I)
        if m:
            after = [x for x in at if x[0] >= m.end()]
            return (after or at)[-1][2]
        for m in ALONE.finditer(s):
            before = [x for x in at if x[1] <= m.start() + 1]
            modified = [x for x in at if re.fullmatch(r"[은운난]?\s*", s[m.end():x[0]]) and x[0] >= m.end()]  # '가장 높은 X'
            found = (modified or before[-1:] or at)[0][2]
        return found

    def _top(self, entry, q, text):
        want = {self.kb.method(kb_ask.PAPER_SUFFIX.sub("", r["method"])) for r in ev.gold(self.kb, entry)["rows"]}
        asked = set(self.catalog.methods_in(entry["question"])) - want
        named = [(s, [x for x in self.catalog.method_mentions(s) if x[2] not in asked]) for s in SENTENCE.split(text)]
        named = [(s, at) for s, at in named if at]
        if not named:
            return {"ok": False, "why": "방법을 말하지 않음"}
        until = next((n for n, (s, _) in enumerate(named) if n and NEXT.search(s)), len(named))  # '다음으로 좋은' 뒤는 2위 이하
        stated = next(((s, at) for s, at in named[:until] if TOP.search(s)), None)
        if not stated and len({x[2] for _, at in named for x in at}) > 1 and not NEXT.search(text):
            return {"ok": False, "why": "순위 없이 여러 방법을 냄"}
        s, at = stated or named[0]
        claim = at[0][2]
        if claim not in want:
            return {"ok": False, "why": f"1위로 {self.kb.label(claim)}를 냄"}
        end = next((x[0] for x in at if x[2] != claim), len(s))
        said = kb_ask.numbers_in(s[at[0][1]:end])
        if said and not said & self.values(claim, q):
            return {"ok": False, "why": f"1위의 값이 다름 {sorted(said)[:3]}"}
        return {"ok": True, "why": "1위가 맞음"}

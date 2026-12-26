"""3-4: 코드 Verifier가 일부러 넣은 오류를 잡는지 모델 없이 잽니다.

기존 판정 라벨(사람의 맞음/틀림)은 이 레포에 없어서, 저장된 답에 오류를 하나씩 넣어 만든 답으로 잽니다.
  바탕 답: 저장된 에이전트 실행(3-3, 3-3b, 3-3c)의 첫 답 중 Verifier를 통과한 것(오류가 없는 답)
  오류 종류(코드가 정해진 규칙으로 넣음):
    number         답의 수치 하나를 근거 어디에도 없는 값으로 바꿈
    number_other   답의 수치 하나를 다른 근거 행의 값으로 바꿈(근거 안에는 있지만 인용한 행의 값은 아님)
    name           답의 방법 이름 하나를 근거에 없는 다른 방법 이름으로 바꿈
    fabricated     근거에 없는 방법과 수치를 가진 항목을 하나 더함(인용 번호는 붙임)
    drop_citation  근거 번호를 모두 지움
    unknown_id     없는 근거 번호를 하나 더함
    hanja          질문에 없는 한자를 넣음
측정: 오류를 넣은 답을 Verifier에 다시 넣어 반려하는지. 오류를 넣지 않은 원본도 같은 경로로 다시 넣어 통과하는지(잘못 반려).
한계: 오류는 제가 Verifier의 규칙을 알고 만든 것이라 규칙이 설계대로 도는지를 보여 줄 뿐, 처음 보는 오류를 잡는지는 보지 못합니다.
질의가 질문과 어긋난 답(근거에는 충실하지만 엉뚱한 행)은 이 점검으로 볼 수 없고 F1로 봅니다.

사용: uv run python -m paper_research_agent.verifier_eval
"""
import json
import re
import sys
from pathlib import Path

from . import agent_eval as ev, kb_ask, names, verifier
from .kbdefs import RUNS

MUTATIONS = ("number", "number_other", "name", "fabricated", "drop_citation", "unknown_id", "hanja")
# 바탕 답을 가져오는 실행(실행 파일, 그 질문 파일). 3-4의 봉인한 test 질문은 쓰지 않습니다.
SOURCES = (("agent_eval33_agent_new.jsonl", "3-3"), ("agent_eval33b_agent_verify.jsonl", "3-3b"),
           ("agent_eval33c_agent_new.jsonl", "3-3c"), ("agent_eval_agent_verify.jsonl", "3-2"))
NUMBER = kb_ask.NUMBER


def fmt(x: float) -> str:
    return f"{x:.1f}"


def fresh_number(material_text: str, seed: float) -> float:
    """근거 글 어디에도 없는 소수 한 자리 수."""
    have = kb_ask.numbers_in(material_text)
    x = round(seed + 3.7, 1)
    while x in have or x > 99.9:
        x = round((x + 1.3) % 99, 1)
    return x


def replace_first(body: str, old: str, new: str) -> str:
    return body.replace(old, new, 1)


def mutate(kind: str, body: str, given: list, pages: dict, material: dict, question: str, kb_methods: list):
    """오류를 넣은 본문. 넣을 곳이 없으면 None."""
    texts = " ".join(material.values())
    numbers = [m for m in NUMBER.findall(re.sub(r"\d{4}\.\d{4,5}", " ", body))]
    if kind == "number":
        have = [n for n in numbers if float(n) in kb_ask.numbers_in(texts)]
        return replace_first(body, have[0], fmt(fresh_number(texts, float(have[0])))) if have else None
    if kind == "number_other":
        # 인용한 행에 없고 다른 행에만 있는 값
        for n in numbers:
            line = next((l for l in body.split("\n") if n in l), body)  # 수치가 있는 줄이 인용한 행만 그 수치의 근거
            cited_here = set(kb_ask.cited_ids(line))
            others = [v for i, t in material.items() if i not in cited_here for v in kb_ask.numbers_in(t)]
            own = {v for i in cited_here if i in material for v in kb_ask.numbers_in(material[i])}
            pick = [v for v in others if v not in own and fmt(v) != n]
            if pick and float(n) in own:
                return replace_first(body, n, fmt(pick[0]))
        return None
    if kind == "name":
        labels = sorted({re.sub(r"\s*\(\d{4}\.\d{4,5}\)\s*$", "", r["method"]) for r in given if r.get("method")}, key=len, reverse=True)
        present = [l for l in labels if len(names.key(l)) >= 3 and l in body]
        # 방법 이름처럼 보이는 것(키 5자 이상, 3단어 이하)만 바꿔 넣습니다. 'A6' 같은 짧은 라벨은 Verifier가 이름으로 읽지 않음
        outside = [m for m in kb_methods if len(names.key(m)) >= 5 and len(m.split()) <= 3
                   and names.key(m) not in names.key(texts) and m not in body]
        return replace_first(body, present[0], outside[0]) if present and outside else None
    if kind == "fabricated":
        return body + "\n- ZetaNet: R@1 61.3 [1]" if given else None
    if kind == "drop_citation":
        stripped = re.sub(r"\s*\[(?:W?\d+\s*,\s*)*W?\d+\]", "", body)
        return stripped if stripped != body else None
    if kind == "unknown_id":
        return body.rstrip() + " [99]"
    if kind == "hanja":
        return None if verifier.CJK.search(question) else body.rstrip() + " 検索 성능입니다."
    raise ValueError(kind)


def recheck(intent: str, question: str, draft: dict, body: str, material: dict, datasets: dict, tail: str = ""):
    """본문을 근거 번호 점검과 근거 점검부터 다시 해서 Verifier에 넣습니다(에이전트가 답을 쓴 직후와 같은 순서).
    tail은 코드가 답 뒤에 붙이는 기준값 블록입니다(원본 그대로 다시 붙임)."""
    answer, check = kb_ask.attach_sources(body, draft["given"], draft["pages"])
    check["unsupported"] = kb_ask.unsupported(body, material, kb_ask.pair_numbers(draft["plan"], draft["given"]))
    return verifier.check(intent, question, draft["plan"], draft["given"], draft["notes"], body + tail, check, material, datasets)


def bases(kb, root: Path = RUNS) -> list:
    """오류 없는 바탕 답: 첫 답이 Verifier를 통과했고 오류 없이 쓰인 것."""
    found = []
    for file, suite in SOURCES:
        path = root / file
        if not path.exists():
            continue
        entries = {e["id"]: e for e in ev.load_questions(ev.SUITES[suite]["questions"])}
        for rec in ev.read_run(path).values():
            if rec["status"] in ("error", "ask_back", "rejected") or not rec.get("drafts") or not rec.get("verdicts"):
                continue
            d = rec["drafts"][0]
            if d.get("error") or not d.get("answer") or not rec["verdicts"][0]["passed"] or not rec.get("decision"):
                continue
            body = verifier.model_body(d["answer"])
            if verifier.says_unknown(body):
                continue
            found.append({"suite": suite, "id": rec["id"], "question": entries[rec["id"]]["question"],
                          "tail": d["answer"][len(body):] if d["answer"].startswith(body) else "",
                          "intent": rec["decision"]["intent"], "draft": d, "body": body,
                          "material": ev.rebuild_material(d["given"], d["pages"])})
    return found


def run(out_dir: Path = RUNS) -> dict:
    kb = kb_ask.KnowledgeBase()
    datasets = kb.kb["datasets"]
    kb_methods = sorted({m["label"] for m in kb.kb["methods"].values() if m["label"]})
    base = bases(kb, out_dir)
    result = {"n_bases": len(base), "by_suite": {s: sum(b["suite"] == s for b in base) for _, s in SOURCES},
              "original": {}, "mutations": {}}
    again = [recheck(b["intent"], b["question"], b["draft"], b["body"], b["material"], datasets, b["tail"]) for b in base]
    result["original"] = {"passed": sum(v.passed for v in again), "n": len(again),
                          "rejected": [f'{b["suite"]}/{b["id"]}' for b, v in zip(base, again) if not v.passed]}
    for kind in MUTATIONS:
        rows = []
        for b in base:
            mutated = mutate(kind, b["body"], b["draft"]["given"], b["draft"]["pages"], b["material"], b["question"], kb_methods)
            if mutated is None or mutated == b["body"]:
                continue
            v = recheck(b["intent"], b["question"], b["draft"], mutated, b["material"], datasets, b["tail"])
            rows.append({"base": f'{b["suite"]}/{b["id"]}', "caught": not v.passed, "kinds": sorted({f.kind for f in v.failures})})
        caught = [float(r["caught"]) for r in rows]
        result["mutations"][kind] = {
            "n": len(rows), "caught": sum(caught), "rate": ev.mean(caught), "ci": ev.bootstrap(caught) if rows else None,
            "kinds": {k: sum(k in r["kinds"] for r in rows) for k in sorted({k for r in rows for k in r["kinds"]})},
            "missed": [r["base"] for r in rows if not r["caught"]]}
    (out_dir / "verifier_mutation.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def report(result: dict) -> str:
    o = result["original"]
    lines = [f'바탕 답 {result["n_bases"]}개(실행별 {result["by_suite"]}). 오류를 넣지 않은 원본을 같은 경로로 다시 넣으면 '
             f'{o["passed"]}/{o["n"]}개가 통과합니다(잘못 반려 {o["n"] - o["passed"]}개: {", ".join(o["rejected"]) or "없음"}).', "",
             "| 넣은 오류 | 답 수 | 반려함 | 잡은 비율 [95% 구간] | 반려 사유(복수) | 놓친 답 |", "| --- | --- | --- | --- | --- | --- |"]
    for kind, m in result["mutations"].items():
        ci = f'[{m["ci"][0]:.2f}, {m["ci"][1]:.2f}]' if m["ci"] else "-"
        kinds = ", ".join(f"{k} {n}" for k, n in m["kinds"].items()) or "-"
        lines.append(f'| {kind} | {m["n"]} | {int(m["caught"])} | {m["rate"]:.2f} {ci} | {kinds} | {", ".join(m["missed"][:6]) or "없음"} |')
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print(report(run()))


if __name__ == "__main__":
    main()

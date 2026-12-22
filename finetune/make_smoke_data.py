"""0단계(파이프라인 점검)용 작은 데이터. 프로젝트 환경에서 돌립니다.

    uv run python finetune/make_smoke_data.py <출력 폴더>

학습 100개와 확인 24개를 만듭니다. 확인용은 학습에 없는 표현을 씁니다. 지금 코드가 못 읽는 표현(방향, 지표를 풀어 쓴 것)이라,
어댑터가 적용되면 베이스와 답이 달라져야 합니다. 성능 평가용이 아닙니다.
"""
import json
import random
import sys
from pathlib import Path

from paper_research_agent import agents, kb_ask

DATASETS = ["MSR-VTT", "MSVD", "DiDeMo", "LSMDC", "ActivityNet", "VATEX"]
METHODS = ["X-Pool", "CLIP4Clip", "X-CLIP", "CAMoE", "CLIP2Video", "UCoFiA", "CenterCLIP", "Cap4Video"]
V2T, T2V = "video-to-text", "text-to-video"
TRAIN_WORDS = {
    "direction": {V2T: ["영상을 넣고 문장을 찾을 때", "비디오로 캡션을 검색할 때", "영상에서 설명 문장을 골라내는 검색에서"],
                  T2V: ["문장으로 영상을 찾을 때", "캡션으로 비디오를 검색할 때", "설명 문장에서 영상을 골라내는 검색에서"]},
    "metric": {"R@1": ["1등이 정답인 비율", "첫 번째 결과가 맞는 비율"], "R@5": ["상위 5개 안에 정답이 드는 비율", "5개 후보 안 적중률"],
               "R@10": ["상위 10개 안에 정답이 드는 비율", "10개 후보 안 적중률"]},
}
EVAL_WORDS = {
    "direction": {V2T: ["영상을 주고 알맞은 글을 찾는 과제에서"], T2V: ["글을 주고 알맞은 영상을 찾는 과제에서"]},
    "metric": {"R@1": ["맨 위 한 개가 맞을 확률"], "R@5": ["다섯 개 안에 들 확률"], "R@10": ["열 개 안에 들 확률"]},
}
FORMS = {"best": "{d}에서 {dr} {m}이 가장 높은 방법은?",
         "higher_than": "{d}에서 {dr} {m}이 {a}보다 높은 방법을 알려줘.",
         "results": "{d}에서 {a}의 {dr} {m}은 얼마야?"}


def examples(kb, words: dict, count: int, seed: int) -> list:
    rng = random.Random(seed)
    tools = agents.tool_set("comparison", hints=True, chain=True)  # 에이전트의 비교 의도가 쓰는 도구 목록
    out, seen = [], set()
    while len(out) < count:
        tool = list(FORMS)[len(out) % len(FORMS)]
        dataset, direction, metric = rng.choice(DATASETS), rng.choice([V2T, T2V]), rng.choice(["R@1", "R@5", "R@10"])
        method = None if tool == "best" else rng.choice(METHODS)
        question = FORMS[tool].format(d=dataset, a=method, dr=rng.choice(words["direction"][direction]),
                                      m=rng.choice(words["metric"][metric]))
        if question in seen:
            continue
        seen.add(question)
        system, user, schema = kb_ask.plan_prompt(kb, question, tools=tools)
        target = {"tool": tool, "method": method, "other_method": None, "dataset": dataset, "metric": metric,
                  "direction": direction}
        out.append({"question": question, "system": system, "user": user, "schema": schema, "target": target})
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    kb = kb_ask.KnowledgeBase()
    for name, rows in (("smoke_train", examples(kb, TRAIN_WORDS, 100, 0)), ("smoke_eval", examples(kb, EVAL_WORDS, 24, 1))):
        with open(folder / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows), rows[0]["question"])


if __name__ == "__main__":
    main()

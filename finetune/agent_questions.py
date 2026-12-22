"""질의 고르기 평가 질문(dev.txt 형식)을 전체 답 평가(agent_eval) 질문으로 바꿉니다.

    uv run python finetune/agent_questions.py sealed2 data/agent/questions_5.json

정답은 agent_eval이 정답 질의를 지식 베이스에 실행해 만듭니다. 설명 질문은 정답 집합이 없습니다.
"""
import json
import re
import sys
from pathlib import Path

import evalset
from paper_research_agent import kb_ask

HIGHEST = r"누가|어느|더 높|더 커"  # 두 방법 중 높은 쪽을 묻는 질문


def entry(kb, row: dict) -> dict:
    gold, ids = row["gold"], row["entity"]
    label = lambda mid: kb.kb["methods"][mid]["label"] if mid else None
    plan = {"tool": gold["tool"], "method": label(ids["method"]), "other_method": label(ids["other_method"]),
            "dataset": ids["dataset"], "metric": gold["metric"], "direction": gold["direction"]}
    if row["intent"] == "explanation":
        kind = None
    elif gold["tool"] == "best" or (ids["other_method"] and re.search(HIGHEST, row["question"])):
        kind = "top"
    else:
        kind = "set"
    return {"id": row["id"], "question": row["question"], "intent": row["intent"], "kind": row["category"],
            "gold_kind": kind, "gold_plan": plan, "judged": False}


def main() -> None:
    kb = kb_ask.KnowledgeBase()
    rows = evalset.load(sys.argv[1], kb)
    overlap = evalset.overlaps(rows, evalset.known_questions() + [r["question"] for n in ("dev", "sealed")
                                                                  for r in evalset.load(n, kb)])
    assert not overlap, overlap
    out = [entry(kb, r) for r in rows]
    Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(out), "questions")


if __name__ == "__main__":
    main()

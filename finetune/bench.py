"""학습 속도 점검. 커널 설치 전후처럼 환경만 바꿔 같은 계산을 두 번 잽니다.

    ~/.venvs/lora/bin/python finetune/bench.py --data smoke_train.jsonl --out bench.json

손실(dropout 끔)을 함께 저장해, 빨라진 커널이 같은 값을 내는지 봅니다. --long은 프롬프트를 늘려 긴 입력도 잽니다.
"""
import argparse
import json
import time

import torch
from transformers import AutoTokenizer

from train import BASE, answer_loss, encode, load_model, read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--long", type=int, default=0, help="user 프롬프트의 도구 목록을 이 횟수만큼 더 붙임")
    args = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = read(args.data)[:args.count]
    if args.long:
        rows = [{**r, "user": "\n\n".join([r["user"]] * (args.long + 1))} for r in rows]
    model = load_model("safe")
    data = [encode(tok, r) for r in rows]

    model.eval()  # dropout을 끄고 손실을 비교
    with torch.no_grad():
        losses = [answer_loss(model, i.to(model.device), a.to(model.device)).item() for i, a in data[:5]]

    model.train()
    def step(ids, answer):
        answer_loss(model, ids.to(model.device), answer.to(model.device)).backward()
        torch.cuda.synchronize()
    step(*data[0])  # 첫 호출은 커널 컴파일이 있어 시간에서 제외
    model.zero_grad()
    start = time.time()
    for ids, answer in data:
        step(ids, answer)
    seconds = (time.time() - start) / len(data)
    result = {"tokens": round(sum(i.shape[1] for i, _ in data) / len(data)), "seconds_per_example": round(seconds, 3),
              "vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2), "eval_losses": losses}
    json.dump(result, open(args.out, "w", encoding="utf-8"), indent=1)
    print("BENCH", result, flush=True)


if __name__ == "__main__":
    main()

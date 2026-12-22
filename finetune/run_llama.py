"""llama.cpp 서버에 평가 요청을 보내 출력을 저장합니다. 표준 라이브러리만 쓰므로 Windows의 파이썬으로 돌립니다.

    python finetune/run_llama.py --eval dev.jsonl --out dev_base.jsonl                 # 어댑터 없는 서버
    python finetune/run_llama.py --eval dev.jsonl --out dev_lora.jsonl --scales 1      # --lora 순서대로 켜는 정도
"""
import argparse
import json

from check_llama import ask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8081")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="", help="쉼표로 구분한 어댑터 세기. 비우면 어댑터를 지정하지 않음")
    args = ap.parse_args()
    scales = [float(x) for x in args.scales.split(",") if x]
    rows = [json.loads(line) for line in open(args.eval, encoding="utf-8")]
    ask(args.server, rows[0], scales, True)  # 첫 호출의 준비 시간은 재지 않습니다.
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            text, seconds = ask(args.server, row, scales, True)
            f.write(json.dumps({"id": row["id"], "output": text, "seconds": round(seconds, 3)}, ensure_ascii=False) + "\n")
    print("saved", args.out, len(rows))


if __name__ == "__main__":
    main()

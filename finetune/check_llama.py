"""llama.cpp 서버의 출력이 HF(peft) 출력과 맞는지 확인합니다. 표준 라이브러리만 씁니다.

    python finetune/check_llama.py --server http://127.0.0.1:8081 --eval smoke_eval.jsonl \
        --hf safe=smoke-safe.hf_eval.jsonl --hf all=smoke-all.hf_eval.jsonl --out smoke_check.json

서버는 어댑터를 --hf에 적은 순서대로 --lora로 올려 둡니다. 요청마다 어댑터를 하나만 켜거나 모두 끕니다.
"""
import argparse
import json
import time
import urllib.request


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def ask(server: str, row: dict, scales: list, schema: bool) -> tuple:
    body = {"messages": [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}],
            "temperature": 0, "seed": 0, "max_tokens": 120, "chat_template_kwargs": {"enable_thinking": False},
            "lora": [{"id": i, "scale": s} for i, s in enumerate(scales)]}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": row["schema"]}}
    start = time.time()
    text = post(f"{server}/v1/chat/completions", body)["choices"][0]["message"]["content"]
    return text.strip(), time.time() - start


def parse(text: str):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def summary(rows: list, outputs: list, reference: list = None) -> dict:
    parsed = [parse(t) for t in outputs]
    out = {"n": len(rows), "json": sum(p is not None for p in parsed),
           "exact": sum(p == r["target"] for p, r in zip(parsed, rows))}
    for field in ("tool", "dataset", "metric", "direction"):
        out[field] = sum(bool(p) and p.get(field) == r["target"][field] for p, r in zip(parsed, rows))
    if reference is not None:
        out["same_as_hf"] = sum(p == parse(h) for p, h in zip(parsed, reference))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8081")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--hf", action="append", required=True, help="이름=파일, 서버의 --lora 순서대로")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.eval, encoding="utf-8")]
    names, hf = [], {}
    for item in args.hf:
        name, path = item.split("=", 1)
        names.append(name)
        hf[name] = [json.loads(line) for line in open(path, encoding="utf-8")]

    # 서버의 채팅 템플릿이 학습 때와 글자까지 같은지
    first = hf[names[0]]
    template_same = sum(
        post(f"{args.server}/apply-template", {"messages": [{"role": "system", "content": r["system"]},
                                                           {"role": "user", "content": r["user"]}],
                                              "chat_template_kwargs": {"enable_thinking": False}})["prompt"] == h["prompt"]
        for r, h in zip(rows, first))

    result = {"template_same": template_same, "n": len(rows), "conditions": {}, "outputs": {}}
    for condition in ["base"] + names:
        scales = [1.0 if n == condition else 0.0 for n in names]
        reference = [h["base"] for h in first] if condition == "base" else [h["lora"] for h in hf[condition]]
        for schema in (False, True):
            key = condition + ("+schema" if schema else "")
            answers = [ask(args.server, r, scales, schema) for r in rows]
            texts = [t for t, _ in answers]
            result["conditions"][key] = {**summary(rows, texts, reference),
                                         "seconds": round(sum(s for _, s in answers) / len(rows), 2)}
            result["outputs"][key] = texts
        result["conditions"][condition + " (HF)"] = summary(rows, reference)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("template_same", template_same, "/", len(rows))
    for key, value in result["conditions"].items():
        print(key, value)


if __name__ == "__main__":
    main()

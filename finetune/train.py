"""Qwen3.5-9B QLoRA 학습과 HF 쪽 출력 저장. 학습 환경(~/.venvs/lora)에서 돌립니다.

    ~/.venvs/lora/bin/python finetune/train.py --train smoke_train.jsonl --eval smoke_eval.jsonl \
        --out ~/lora-work/adapters/smoke-safe --modules safe

데이터 한 줄은 {"system", "user", "target"(JSON 객체)}입니다. 프롬프트는 채팅 템플릿(생각 끔)으로 만들고
target의 JSON만 학습합니다.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

# setup_env.sh가 만든 컴파일러 래퍼. 없으면 linear attention 커널(fla-core)이 CPU 대체 경로로 빠집니다.
ZIG_CC = Path(sys.prefix) / "bin" / "zig-cc"
if ZIG_CC.exists():
    os.environ.setdefault("CC", str(ZIG_CC))

BASE = Path.home() / "lora-work" / "Qwen3.5-9B"
ATTENTION_AND_MLP = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
LINEAR_ATTENTION = "in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj"
# 텍스트 모델에만 붙입니다(이미지 인코더와 mtp 머리는 제외). safe는 llama.cpp에서 원본 가중치를 합치지 않는 층만입니다.
MODULES = {"safe": rf".*language_model\.layers\..*\.({ATTENTION_AND_MLP})",
           "all": rf".*language_model\.layers\..*\.({ATTENTION_AND_MLP}|{LINEAR_ATTENTION})"}


def read(path: str) -> list:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def prompt_text(tok, row: dict) -> str:
    messages = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tok, row: dict) -> tuple:
    """(입력 id, 정답 id). 손실은 정답 부분에서만 냅니다."""
    prompt = tok(prompt_text(tok, row), add_special_tokens=False)["input_ids"]
    answer = tok(json.dumps(row["target"], ensure_ascii=False), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return torch.tensor([prompt + answer]), torch.tensor(answer)


def answer_loss(model, ids, answer):
    """정답 구간의 logits만 계산합니다. 전체 프롬프트의 logits(어휘 25만)를 만들면 VRAM이 모자랍니다."""
    logits = model(input_ids=ids, logits_to_keep=len(answer) + 1, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), answer)


def prepare(model):
    """peft의 prepare_model_for_kbit_training은 lm_head와 임베딩을 float32로 바꿔 12GB를 넘깁니다. 필요한 것만 합니다."""
    del model.model.visual  # 이미지 인코더는 텍스트 학습에 쓰지 않습니다.
    torch.cuda.empty_cache()
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def load_model(modules: str, rank: int = 16):
    """4비트(NF4) 베이스에 LoRA를 붙인 학습 준비 상태의 모델."""
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(BASE, quantization_config=quant, device_map={"": 0},
                                                        dtype=torch.bfloat16)
    print(f"loaded, VRAM {torch.cuda.memory_allocated() / 1024**3:.2f} GB", flush=True)
    model.config.text_config.use_cache = False
    model = prepare(model)
    print(f"without vision, VRAM {torch.cuda.memory_allocated() / 1024**3:.2f} GB", flush=True)
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                            target_modules=MODULES[modules], task_type="CAUSAL_LM"))


def generate(model, tok, rows: list) -> list:
    out = []
    for row in rows:
        ids = tok(prompt_text(tok, row), add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        with torch.no_grad():
            seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=120,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        out.append(tok.decode(seq[0, ids.shape[1]:], skip_special_tokens=True).strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modules", choices=list(MODULES), default="safe")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = load_model(args.modules, args.rank)
    model.print_trainable_parameters()

    train = [encode(tok, r) for r in read(args.train)]
    print(f"{len(train)} examples, longest {max(i.shape[1] for i, _ in train)} tokens", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = args.epochs * ((len(train) + args.accum - 1) // args.accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    model.train()
    start = time.time()
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        total = 0.0
        for i in range(0, len(order), args.accum):
            group = order[i:i + args.accum]
            for j in group:
                ids, answer = train[j]
                loss = answer_loss(model, ids.to(model.device), answer.to(model.device))
                (loss / len(group)).backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        print(f"epoch {epoch + 1}: loss {total / len(train):.4f}, {time.time() - start:.0f}s, "
              f"VRAM max {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB", flush=True)

    out = Path(args.out)
    model.save_pretrained(out)
    model.eval()
    model.config.text_config.use_cache = True
    rows = read(args.eval)
    with_adapter = generate(model, tok, rows)
    with model.disable_adapter():
        without = generate(model, tok, rows)
    with open(out / "hf_eval.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row, a, b in zip(rows, with_adapter, without):
            f.write(json.dumps({"question": row["question"], "prompt": prompt_text(tok, row), "lora": a, "base": b},
                               ensure_ascii=False) + "\n")
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()

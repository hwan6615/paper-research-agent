#!/bin/bash
# WSL에서: bash finetune/setup_env.sh
# 학습 환경, 원본 모델, llama.cpp 변환 스크립트를 OneDrive 밖(WSL 홈)에 준비합니다.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
MODEL_REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
LLAMA_TAG=b13597
WORK="$HOME/lora-work"
VENV="$HOME/.venvs/lora"
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$WORK"
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
UV_LINK_MODE=copy uv pip install --python "$VENV/bin/python" -r "$HERE/requirements.txt"
# triton은 C 컴파일러가 있어야 GPU 커널을 만듭니다. sudo 없이 ziglang을 cc로 씁니다(train.py가 CC로 지정).
printf '#!/bin/sh\nexec "%s" -m ziglang cc "$@"\n' "$VENV/bin/python" > "$VENV/bin/zig-cc"
chmod +x "$VENV/bin/zig-cc"
[ -d "$WORK/llama.cpp" ] || git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
"$VENV/bin/hf" download Qwen/Qwen3.5-9B --revision "$MODEL_REV" --local-dir "$WORK/Qwen3.5-9B"
"$VENV/bin/python" -c "import torch, transformers; print('torch', torch.__version__, torch.cuda.is_available(), 'transformers', transformers.__version__)"
echo SETUP DONE

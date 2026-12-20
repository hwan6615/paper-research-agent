#!/bin/bash
# WSL에서 이 프로젝트를 돌릴 때 source로 읽습니다: source scripts/wsl_env.sh
# - venv는 OneDrive 밖(WSL 홈)에 둡니다. OneDrive가 .venv의 파일 수천 개를 동기화하지 않게 하기 위해서입니다.
# - Windows의 Ollama에는 WSL 가상 어댑터 주소(기본 게이트웨이)로 접속합니다.
#   Windows에서 OLLAMA_HOST=<그 주소>:11434 로 Ollama를 띄워야 닿습니다(README 참고).
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/paper-research-agent"
export UV_LINK_MODE=copy
export OLLAMA_HOST="${OLLAMA_HOST:-$(ip route | awk '/default/ {print $3}'):11434}"

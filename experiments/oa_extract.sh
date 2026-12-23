#!/usr/bin/env bash
# 6단계 B: 논문 원문을 Ontology Anything(로컬 qwen3.5:9b)으로 추출합니다. WSL에서 레포 루트에서 실행합니다.
#   bash experiments/oa_extract.sh <economical|balanced> <출력 폴더> <arXiv id>...
# economical은 빠진 관계를 다시 묻는 두 번째 호출을 하지 않습니다. balanced는 Ontology Anything의 기본 동작입니다.
# 이미 끝난 논문(출력 JSON이 있음)은 건너뛰어, 끊기면 같은 명령으로 이어서 돕니다.
# Ollama에 닿지 않으면 결과를 저장하지 않고 중단합니다(실패한 결과가 끝난 논문으로 남지 않게).
# 설치와 버전: ~/.local/bin/ontology-anything (main 70ed464를 빌드한 것). 설정 파일은 여기서 만듭니다.
set -u
mode=$1; out=$2; shift 2
repo=$PWD
source scripts/wsl_env.sh >/dev/null
url=${OLLAMA_HOST:-localhost:11434}
case $url in http*) ;; *) url=http://$url ;; esac
host=$(echo "$url" | sed -E 's#https?://([^:/]+).*#\1#')

work=$(mktemp -d)
cat > "$work/config.toml" <<CFG
[provider]
default_provider = "ollama"

[[providers]]
name = "ollama"
kind = "ollama"
base_url = "$url"
text_model = "qwen3.5:9b"
num_ctx = 16384
keep_alive = "10m"
think = false
max_output_tokens = 4096   # 없으면 반복 생성이 약 15,000토큰까지 이어집니다
timeout_secs = 1800
CFG
export ONTOLOGY_CONFIG=$work/config.toml
# 설정한 Ollama 말고는 밖으로 나가지 못하게 합니다
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export NO_PROXY=$host,localhost,127.0.0.1

# 프록시를 죽은 주소로 둔 상태이므로 접속 확인은 프록시 없이 합니다
ollama_up() { curl --noproxy '*' -sf -m 30 "$url/api/tags" > /dev/null; }

mkdir -p "$out"
out=$(cd "$out" && pwd)
for id in "$@"; do
  if [ -s "$out/$id.$mode.json" ]; then echo "$id $mode skip"; continue; fi
  if ! ollama_up; then echo "Ollama unreachable at $url, stopping"; rm -rf "$work"; exit 1; fi
  cp "$repo/raw/parsed/$id.md" "$work/$id.md"
  start=$(date +%s)
  (cd "$work" && "$HOME/.local/bin/ontology-anything" extract "$id.md" --provider ollama \
      --schema "$repo/experiments/oa_schema.yaml" -m strict --execution-mode "$mode" -v \
      > "$out/$id.$mode.json.part" 2> "$out/$id.$mode.log")
  code=$?
  if [ $code -ne 0 ] && ! ollama_up; then echo "$id $mode exit=$code, Ollama unreachable, not saved"; rm -rf "$work"; exit 1; fi
  # 종료 코드 3은 일부 조각이 실패한 채 끝난 것(출력은 있음)
  if [ $code -eq 0 ] || [ $code -eq 3 ]; then mv "$out/$id.$mode.json.part" "$out/$id.$mode.json"; fi
  echo "$id $mode exit=$code seconds=$(( $(date +%s) - start )) bytes=$(stat -c %s "$out/$id.$mode.json" 2>/dev/null || echo 0)"
done
rm -rf "$work"

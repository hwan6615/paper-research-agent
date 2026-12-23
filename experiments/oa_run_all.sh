#!/usr/bin/env bash
# 6단계 B: 지식 베이스의 33편을 Ontology Anything 기본 설정(balanced)으로 추출합니다. WSL에서 레포 루트에서 실행합니다.
#   bash experiments/oa_run_all.sh
# Windows에서 Ollama가 떠 있어야 합니다. 중간에 멈춰도 다시 실행하면 끝난 논문은 건너뜁니다.
ids=$(python3 -c "import json; print(*sorted(json.load(open('kb/kb.json', encoding='utf-8'))['papers']))")
bash experiments/oa_extract.sh balanced eval/runs/oa_full $ids && echo ALL DONE

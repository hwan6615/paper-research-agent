# paper-research-agent

한국어로 물으면 로컬 모델이 도구를 골라 논문 지식 그래프와 위키를 조회하고, 답의 수치와 이름을 코드가 원문과 대조해 근거와 함께 답하는 리서치 에이전트입니다. 전체 설계는 `docs/DESIGN.md`에 있습니다. 작업 전에 먼저 읽습니다.

## 지금 단계

5단계: 한국어 tool calling finetuning. 실제 도구 스키마와 지식 베이스의 이름으로 한국어 질문과 정답 호출을 코드로 만들고(Router 예시와 겹치지 않게 나눔), Qwen3.5 9B를 QLoRA로 학습해 llama.cpp에서 어댑터를 켜고 끄며 비교합니다(`docs/DESIGN.md`의 단계별 계획). 계획을 먼저 보여 주고 확인을 받은 뒤 시작합니다. 다음 단계로 넘어가기 전에 사용자에게 결과를 보여 줍니다.

4단계에서 남긴 것(필요해지면 다룸): 검색한 교훈의 `method = null` 때문에 `results`/`higher_than` 질문이 `best`로 바뀌는 해가 있고(질의 이름 정확 70개에서 62개), Verifier는 질의 이름 선택을 검사하지 않아 이를 잡지 못합니다. 고치면 새 질문 세트로 다시 재야 합니다. 5단계의 tool calling 학습 결과를 볼 때 이 혼동을 함께 봅니다.

3단계에서 남긴 것: `check_table_row`를 그래프에 연결하지 않았고, Qwen4-35B 생각 모드(어려운 다단계 질문의 답 쓰기)를 하지 않았으며, Verifier가 서술 문장 속 방법 이름을 대조하지 않습니다.

끝난 단계(결과는 README에 있음):

- 0단계: 새 레포와 재현. 기존 kb_ask 판정 질문 19개 재현과 회귀 테스트 고정
- 1단계: 조회 함수를 MCP 도구 5개로 노출. MCP를 거쳐도 0단계와 같은 답
- 2단계: 의도 Router(`docs/ROUTER.md`). 임베딩/임베딩 + LLM/LLM 조건 비교. Decision 1.0 비교는 아직 하지 않음
- 3단계: 의도별 에이전트(LangGraph 하위 그래프 3개)와 코드 Verifier, 판단 모델/재분류, 섞인 질문의 순차 조회. 기존 kb_ask와의 비교 표는 README의 3단계 요약
- 4단계: 피드백 메모리. 봉인한 질문 71개에서 첫 답의 Verifier 실패가 25개에서 4개로 줄었고(차이 -0.30 [-0.41, -0.18]), 최종 F1 차이는 +0.06 [-0.00, +0.13]으로 좋아졌다고 말할 수 없음

## 가져올 기존 레포 (모두 github.com/hwan6615)

- ontology-llm-wiki: 지식 베이스, 조회 함수, 근거 점검, 판정 도구
- Multi-Agent-Tech-Blog-Automation: LangGraph 구조와 피드백 메모리 아이디어 (OpenAI/Milvus는 쓰지 않음)
- RAG-Agent-Demo: 하이브리드 도구 검색, 자가 수정 루프
- Korean-ToolCalling-LoRA: 학습/평가/채점 코드, 한글 값 소실 비율 지표

## 환경

- RTX 3060 12GB, RAM 16GB, WSL2 Ubuntu, Python 3.12, uv
- Ollama 모델: qwen3.5:9b, bge-m3, Qwen4-35B-A3B IQ2_M (bartowski GGUF)
- Ollama가 Windows 쪽에서 돌고 있을 수 있으니, WSL에서 접속 주소를 먼저 확인합니다.
- Qwen4-35B를 띄우면 RAM 2.5GB, VRAM 약 0.5GB만 남습니다. 35B와 다른 모델(의사결정 모델, bge-m3, 9B)을 동시에 올리지 않습니다.

## 확정된 결정

- 논문 묶음: 기존 video retrieval 33편 그대로
- 의사결정 모델: Jev와 비슷한 공개 모델(Decision 1.0 소형 우선). bge-m3 임베딩 분류와 로컬 LLM 분류를 비교 조건으로 둠
- finetuning: Qwen3.5 9B를 한국어 tool calling으로 QLoRA 학습. 12GB에 맞는 작은 Qwen4가 나오면 같은 데이터로 교체
- 답 작성: 어려운 다단계 질문만 Qwen4-35B 생각 모드
- 온톨로지 도구 (2026-12-22): Open Ontologies의 graph.ttl 검사(닫힌 SHACL + 닫힌 세계 어휘 검사 vocab_check, `kb_check.py`)는 5단계 전 추가 작업으로 완료(결과는 README의 KB 검사). Ontology Anything은 6단계에서 로컬 9B로 33편을 다시 추출해 kb_build와 비교하는 실험으로 씀. 둘 다 Ollama만으로 돌게 설정
- 아직 정하지 않음: 웹/arXiv 검색 도구 허용 여부

## 원칙

- 완전 로컬. OpenAI, Tavily 같은 외부 API는 쓰지 않습니다.
- 근거 번호는 모델이 아니라 코드가 붙이고, 원문에 없는 수치와 이름은 코드가 표시합니다.
- 단계마다 기준선과 비교한 결과 표를 README에 남기고, 차이는 질문 단위 부트스트랩 95% 구간으로 보고합니다. 한계도 함께 적습니다.
- 논문 원문(raw/), 모델 가중치, 어댑터, 대용량 산출물은 커밋하지 않습니다.
- 모델이 만든 코드를 실행하는 평가는 별도 프로세스와 시간 제한을 둡니다.

## 문서 작성 규칙 (README, docs)

- 한국어 습니다체, 짧고 직접적인 문장
- em-dash, 가운뎃점(·) 대신 슬래시(/), 따옴표 남용 금지
- "파인튜닝" 대신 "finetuning"
- 무언가를 뺄 때는 "제외하다" (빼다는 산술에만)

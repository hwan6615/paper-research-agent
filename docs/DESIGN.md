# 개인 프로젝트 통합 설계: 한국어 논문 리서치 에이전트

2026-12-20 확정, 2026-12-22 온톨로지 도구 추가

## 한 줄 소개

**한국어로 물으면 로컬 모델이 도구를 골라 논문 지식 그래프와 위키를 조회하고, 답의 수치와 이름을 코드가 원문과 대조해 근거와 함께 답하는 리서치 에이전트**입니다. RTX 3060 12GB 한 장에서 학습부터 서빙, 평가까지 모두 돕니다.

이 프로젝트가 보여 주려는 것은 세 가지입니다.

- **끝까지 도는 시스템:** 논문 수집, 지식 구축, 도구 호출, 멀티 에이전트 답 작성, 검증, 화면이 한 레포에서 이어집니다.
- **내가 학습한 모델이 실제 도구 위에서 어떻게 동작하는지:** Korean-ToolCalling-LoRA에서 남은 문제(한글 인자 값이 영어로 바뀌는 현상)를 벤치마크가 아니라 논문명, 데이터셋명 같은 실제 인자 위에서 다시 측정합니다.
- **측정과 한계를 적는 습관:** 기존 프로젝트처럼 기준선과 비교하고, 신뢰구간과 실패 유형을 README에 남깁니다.

가장 중요한 설계 원칙은 Ontology LLM Wiki에서 가져옵니다. 근거 번호는 모델이 아니라 코드가 붙이고, 원문에 없는 수치는 코드가 표시합니다. 에이전트가 늘어나도 이 원칙은 그대로 둡니다.

## 기존 프로젝트 4개

네 프로젝트는 각자 한 층씩 잘 만들어져 있고, 서로의 빈 곳을 채웁니다. 지식은 Ontology LLM Wiki에만 있고, 여러 단계 흐름은 Multi-Agent에만 있으며, 모델 학습은 LoRA에만 있습니다.

| 레포 | 하는 일 | 강점 | 알려진 한계 |
| --- | --- | --- | --- |
| [ontology-llm-wiki](https://github.com/hwan6615/ontology-llm-wiki) | video retrieval 논문 33편에서 위키(md)와 RDF 그래프를 만들고, 질문을 도구 하나로 바꿔 SPARQL로 조회한 뒤 근거 번호와 함께 답함. 로컬 qwen3.5:9b + bge-m3 | 근거를 코드가 붙이고 원문 표와 대조함 / 이름 잇기를 모델 없이 함 / 사람 + LLM 판정과 부트스트랩 구간까지 있는 평가 / 화면(kb\_ui) | 질문 하나에 도구 하나(kb\_ask의 plan)라 여러 단계 질문을 못 함 / T-box가 코드에 고정 / 33편, 한 도메인, 영어 질문 / 비교 질문 재현율 0.42 |
| [Multi-Agent-Tech-Blog-Automation](https://github.com/hwan6615/Multi-Agent-Tech-Blog-Automation) | LangGraph로 Researcher, Writer, Editor, Router를 순환시키고, Editor의 반려 피드백을 Milvus에 저장해 다음 글에 반영 | 순환 그래프와 장기 기억 구조 / LangSmith 추적 / Streamlit 화면 | gpt-4o-mini와 Tavily에 의존 / 피드백 반영 효과를 숫자로 재지 않음 / Milvus가 Docker 3개 컨테이너라 무거움 |
| [RAG-Agent-Demo](https://github.com/hwan6615/RAG-Agent-Demo) | xLAM 도구 1,000여 개 중 질문에 맞는 도구를 BM25 0.3 + 벡터 0.7로 찾고 gpt-4o-mini로 재정렬한 뒤, 최대 5단계 동안 호출하고 실패 시 인자를 고쳐 재시도 | 도구가 많을 때 도구 검색을 따로 둔 구조 / 자가 수정 루프 | 대부분 도구가 Mock이라 실행 결과가 의미 없음 / 검색 정확도 30% 개선의 평가셋이 공개되지 않음 / OpenAI 의존 |
| [Korean-ToolCalling-LoRA](https://github.com/hwan6615/Korean-ToolCalling-LoRA) | xLAM 질의를 한국어로 번역해 Qwen2.5 1.5B LoRA / 7B QLoRA를 학습하고 FunctionChat-Bench로 평가 | 12GB에서 직접 학습과 평가 / 부트스트랩 구간과 실패 유형 분석 / 데이터 파이프라인이 정리됨 | 7B 인자 정확도(정답만) 10.2%p 하락 / 한글 값이 출력에서 사라진 비율 49.8% / 학습 정답에 한글이 없음 / seed 1개 / build\_mix.py(한국어 값 데이터 섞기)는 만들었지만 학습 전 |

통합할 때 그대로 살릴 것은 Ontology LLM Wiki의 근거 점검 코드와 평가 방식, LoRA의 학습/평가 파이프라인입니다. 바꿀 것은 OpenAI 의존(Multi-Agent, RAG-Agent-Demo)과 Mock 도구입니다. 통합 프로젝트에서는 모든 도구가 실제 지식 베이스를 읽습니다.

## 통합 아키텍처

질문 하나는 Router, 의도별 에이전트, Verifier를 차례로 거치고, Verifier를 통과한 답만 사용자에게 나갑니다. 실제 서비스도 대체로 분류, 전문 처리, 검증, 재시도 순서로 움직이므로 방향은 맞습니다. 다만 세 가지를 지켜야 실제로 쓸 만해집니다. 싸고 빠른 판단을 먼저 쓰고 애매할 때만 큰 모델을 부릅니다. 검증 기준은 의도마다 명시하고, 코드로 확인할 수 있는 것은 코드로 확인합니다. 재시도 횟수와 실패했을 때의 답을 미리 정해 둡니다.

```text
한국어 질문
   |
Router (의도 판단: 임베딩 분류 -> 판단 모델 -> 애매하면 되묻기)
   |-- 확신 낮음 --> 되묻기
   |
   +--> 관계 에이전트 / 비교 에이전트 / 설명 에이전트   (LangGraph 하위 그래프, MCP 도구 사용)
                     |
                  Verifier (코드: 수치/이름/한자 검사, 판단 모델: 질문에 답했는가)
                     |-- 기준 미달 --> 같은 에이전트 재시도 (최대 2회)
                     |-- 의도 오분류 --> Router 재분류 (1회)
                     |-- 통과 --> 근거 번호가 붙은 답
                     |-- 예산 소진 --> 찾은 것만 알리고 모른다고 답함
```

Verifier를 통과하지 못한 답은 같은 에이전트로 돌아가 다시 쓰고, 의도 자체가 틀렸으면 Router로 돌아갑니다.

### Router

- **의도 5개:** 관계(X와 비교한 논문은?), 비교(어느 방법이 더 높나?), 설명(이 방법은 무엇인가?), 범위 밖, 모호입니다. 기존 판정 질문이 이미 관계/비교/설명으로 나뉘어 있어 그 라벨을 그대로 씁니다.
- **1차 판단:** 질문과 의도별 예시 질문의 bge-m3 유사도를 봅니다. 1위 점수가 임계값보다 높고 2위와 차이가 충분하면 바로 보냅니다.
- **2차 판단:** 애매하면 로컬 LLM이 구조화 출력(의도 하나와 확신 정도)으로 분류합니다. 이 자리에 Jev와 비슷한 공개 의사결정 모델을 쓰는 방법도 비교했지만, 더 낫다고 할 수 없어 로컬 LLM을 유지합니다([비교 결과](RESULTS.md#의사결정-모델-비교)).
- **되묻기:** 그래도 확신이 낮으면 LangGraph의 human-in-the-loop 기능으로 사용자에게 한 번 묻습니다.
- **섞인 질문:** “CLIP4Clip과 비교한 논문 중 가장 높은 방법은?”처럼 두 의도가 섞이면 Router가 의도를 순서대로 내고, 에이전트를 차례로 부릅니다. 같은 판단 모델로 난이도도 정해, 어려운 다단계 질문만 Qwen4-35B 생각 모드로 답을 쓰게 합니다.

### 의도별 에이전트

세 에이전트는 같은 MCP 도구 서버를 쓰지만 쓸 수 있는 도구, 프롬프트, 출력 형식이 다릅니다. 관계 에이전트는 관계 조회와 표 행 대조, 비교 에이전트는 결과 순위와 두 방법 비교, 설명 에이전트는 위키 읽기만 씁니다. 에이전트마다 도구가 2\~3개뿐이라 작은 로컬 모델도 도구를 고르기 쉽고, 검증 기준도 의도별로 분명해집니다. Router 없이 도구를 모두 가진 단일 에이전트를 비교 조건으로 두어, 라우팅이 실제로 도움이 되는지 확인합니다.

### Verifier

| 의도 | 코드로 확인 | 판단 모델로 확인 (예/아니오 확률) |
| --- | --- | --- |
| 관계 | 답에 나온 방법이 그래프의 관계 행에 있는가 / 모든 항목에 근거 번호가 있는가 | 질문이 물은 방법에 대한 관계인가 |
| 비교 | 수치가 근거 행에 있는가 / 데이터셋, 분할, 방향이 같은가 / 기준값이 붙었는가 | 질문이 물은 지표와 방향에 답했는가 |
| 설명 | 근거 위키 id가 있는가 / 언급한 이름이 위키에 있는가 | 질문에 답했는가 / 원문에 없는 주장이 있는가 |

- 코드 검사는 ontology-llm-wiki의 unsupported(), attach\_sources(), 표 대조 코드를 그대로 씁니다. 한국어 답에 한자나 깨진 문장이 섞였는지도 코드로 검사합니다. 로컬 측정에서 Qwen4-35B 2bit와 qwen3.5:9b 모두 한자가 섞인 답을 냈기 때문입니다.
- 코드 검사에서 실패하면 실패한 항목을 붙여 같은 에이전트에 다시 쓰게 합니다(최대 2회).
- 판단 모델이 질문과 다른 의도의 답이라고 보면 Router로 돌아가 한 번 재분류합니다.
- 예산을 다 쓰면 확인된 항목만 내고 나머지는 모른다고 답하며, 이 경우를 로그에 남겨 평가와 피드백 메모리에 씁니다.

### 시스템 층

| 층 | 구성 | 출처 |
| --- | --- | --- |
| 화면 | 라우팅 결과, 에이전트 단계, Verifier 판정, 근거 그래프 | ontology-llm-wiki의 kb\_ui 확장 |
| 에이전트 | LangGraph v1: Router, 하위 그래프 3개, Verifier | Multi-Agent의 그래프 구조 |
| 도구 | MCP 서버, 도구 6개(주제 검색은 2026-12-26에 더함) | ontology-llm-wiki의 조회 함수 |
| 모델 서빙 | Ollama(qwen3.5:9b, bge-m3, Qwen4-35B-A3B IQ2\_M) + llama.cpp server(LoRA 어댑터) | Korean-ToolCalling-LoRA |
| 메모리 | 피드백 저장소(SQLite) | Multi-Agent의 장기 기억 아이디어 |
| 지식 베이스 | graph.ttl, kb.json, 위키 md, 원문 표 | ontology-llm-wiki의 kb/ |

## 기존 레포가 맡는 부분

기존 레포는 그대로 공개해 두고, 새 레포가 각 레포의 핵심 코드를 가져와 한 시스템으로 잇습니다. 새로 짜는 부분은 도구 서버, 에이전트 그래프, 한국어 도구 호출 데이터 세 가지입니다.

| 기존 레포 | 통합 프로젝트에서 맡는 부분 | 가져오는 것 | 바꾸는 것 |
| --- | --- | --- | --- |
| ontology-llm-wiki | 지식 베이스와 도구 구현, 근거 검증 | kb/ 전체(graph.ttl, kb.json, 위키), kb\_ask의 조회 함수, names.py(이름 잇기), tables.py와 unsupported()/attach\_sources()(근거 점검), 판정 도구(human\_eval, llm\_judge) | 질문 하나에 도구 하나를 고르던 plan() 대신, 같은 조회 함수를 MCP 도구로 노출해 에이전트가 여러 번 부름 |
| Multi-Agent-Tech-Blog-Automation | 에이전트 흐름과 피드백 메모리 | LangGraph의 노드/조건부 엣지 구조, Editor의 반려와 재작성 루프, 피드백을 저장해 다음 작업에 쓰는 아이디어 | Editor를 LLM 비평이 아니라 코드 검증(Verifier)으로 바꿈 / Milvus 대신 파일 하나짜리 저장소 / OpenAI 대신 로컬 모델 |
| RAG-Agent-Demo | 도구 선택과 자가 수정 | BM25 + 벡터 하이브리드 도구 검색, 최대 단계 제한, 실패 메시지를 보고 인자를 고쳐 다시 부르는 루프 | Mock 대신 모든 도구가 실제 지식 베이스를 읽음 / 도구 수를 늘려 가며 도구 검색의 효과를 직접 잼 |
| Korean-ToolCalling-LoRA | 한국어 도구 호출 모델 | 학습(train.py), 평가와 채점(eval\_fcb, score\_fcb, diag\_fcb), 한글 값 소실 비율 지표 | 학습 데이터를 xLAM 번역이 아니라 이 프로젝트의 실제 도구와 한국어 질문으로 만듦 / Qwen2.5에서 Qwen3.5로 올림 |

## 새로 적용할 기술

지금 쓰는 도구(Ollama, LangGraph, TRL)는 그대로 두고, 표준화와 측정에 도움이 되는 것만 더합니다. 기준은 RTX 3060 12GB 한 장에서 돌아가는가, 그리고 결과를 숫자로 보여 줄 수 있는가입니다.

| 기술 | 어디에 쓰나 | 12GB에서 | 판단 |
| --- | --- | --- | --- |
| [MCP Python SDK (FastMCP)](https://py.sdk.modelcontextprotocol.io/server/index.md) | 지식 베이스 조회 함수를 표준 도구 서버로 노출. 반환 타입을 Pydantic으로 적으면 스키마가 자동으로 만들어지고 결과가 검증됨 | GPU를 쓰지 않음 | 적용 |
| 구조화 출력 (Ollama schema, [llama-server json\_schema/grammar](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/server/README.md)) | 도구 인자와 답 형식을 항상 유효한 JSON으로 받음. kb\_ask의 plan()이 이미 이 방식 | 추가 부담 없음 | 적용 |
| [llama.cpp server](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/server/README.md) | LoRA 어댑터 여러 개를 올려 두고 요청마다 켜고 끌 수 있음(`--lora`, 요청의 `lora` 필드, `/lora-adapters`). `--jinja`로 OpenAI 방식 tool calling 지원. 베이스와 finetuning 모델을 같은 서버에서 A/B 비교 | GGUF 양자화로 9B까지 무리 없음 | 적용 (Ollama와 병행) |
| vLLM | 동시 사용자 처리에 강함. [Red Hat 비교 글](https://developers.redhat.com/articles/2026/06/15/llamacpp-vs-vllm-choosing-right-local-llm-inference-engine)은 단일 사용자와 작은 VRAM에는 llama.cpp 계열을 권함 | 동시 처리 이점이 거의 없음 | 보류 (공부용으로 마지막에 비교만) |
| [Qwen4-35B-A3B](https://raw.githubusercontent.com/QwenLM/Qwen4/main/README.md) | 지금 공개된 유일한 Qwen4 오픈 모델(MoE, 토큰당 활성 약 3B, Apache 2.0). llama.cpp, Unsloth, Llama-Factory 지원. 공식 README는 더 작은 크기가 나올 예정이라고만 함 | [The Batch](https://www.deeplearning.ai/the-batch/local-models-shrinking-footprint/) 기준 3bit에 메모리 18GB 이상과 SSD 약 20GB, 4bit에 21\~25GB. 직접 측정(2026-12-13): IQ2\_M(25.5GB)이 RTX 3060 12GB + RAM 16GB에서 초당 43\~44토큰으로 돌아감. 생각 모드로 30문제 중 29개(qwen3.5:9b 생각 모드 18개). 다만 실행 중 RAM 2.5GB, VRAM 493MB만 남고 답에 한자가 섞이는 경우가 있음. finetuning은 어려움 | 적용 (어려운 질문의 답 작성), 소형 Qwen4가 나오면 finetuning 대상 |
| [Qwen3.5 소형 모델](https://www.marktechpost.com/2026/03/02/alibaba-just-released-qwen-3-5-small-models-a-family-of-0-8b-to-9b-parameters-built-for-on-device-applications/) (0.8B / 2B / 4B / 9B) | 9B는 지금 지식 베이스를 만든 모델과 같음. 소형 Qwen4가 나올 때까지 finetuning 파이프라인을 이 모델로 먼저 만듦 | 4B LoRA는 여유, 9B QLoRA는 기존 7B QLoRA 최대 7.19GB로 미루어 가능할 것으로 추정 | 적용 (교체 가능하게) |
| [EXAONE 4.0 1.2B](https://raw.githubusercontent.com/LG-AI-EXAONE/EXAONE-4.0/main/README.md) | 한국어 소형 모델, tool calling 지원(BFCL-v3 55.7). 비상업(NC) 라이선스 | 가벼움 | 비교 기준으로만 |
| 공개 의사결정 모델 (Jev와 비슷한 방식) | 생성 없이 선택지 확률(Choice), 예/아니오 확률, 등급 점수만 냄. Router의 의도 판단과 Verifier의 판단 부분에 씀. 후보: [Decision 1.0](https://arxiv.org/pdf/2611.18629)(0.6B\~9B, Apache 2.0, 9B가 일부 항목에서 Jev보다 높음), [Nemotron 3.5 Decision](https://thenewstack.io/nvidia-nemotron-decision-model/)(8.5B, OpenMDW), [Strands Decider 2B](https://thenewstack.io/aws-decider-models-agents/)(라이선스 미확인) | Decision 1.0의 0.8B/2B/4B는 여유. Nemotron은 BF16 약 17GB라 넘침, NVFP4(4\~6GB)는 RTX 3060에서 지원되는지 확인 필요. 세 모델 모두 한국어 성능은 확인되지 않음 | 비교 뒤 쓰지 않음 (d1 3B와 Nemotron을 Router에서 비교, Decision 1.0은 재지 않음) |
| 임베딩 기반 의도 분류 (semantic router) | 의도별 예시 질문을 bge-m3로 임베딩해 가장 가까운 의도를 고름. 의사결정 모델의 비교 기준이자, 한국어에서 의사결정 모델이 약할 때의 대안 | 수백 MB | 적용 |
| [LangGraph v1](https://docs.langchain.com/oss/python/releases/langgraph-v1.md) | 체크포인트(대화 상태 저장)와 human-in-the-loop가 핵심 기능. 되묻기와 재시도 상태 관리에 씀 | 해당 없음 | 적용 |
| GraphRAG 계열 ([GraphRAG-Bench 분석](https://arxiv.org/pdf/2506.05690), [LightRAG](https://arxiv.org/pdf/2410.05779v2.pdf)) | 분석 논문은 그래프가 여러 단계 추론과 요약에서 이기고 단일 사실 조회에서는 일반 RAG와 비슷하다고 보고함(기존 470문제 결과와 같은 방향). LightRAG는 엔티티/관계를 자동 추출하고 증분 갱신이 쉬움 | 9B로 추출 가능, 시간이 오래 걸림 | 선택 (설명 질문 비교 기준) |
| [BFCL v4](https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html) | 웹 검색, 메모리, 형식 민감도 같은 에이전트형 tool calling 평가. 재현 코드 공개 | 평가만 | 선택 (외부 기준 점검) |

온톨로지 도구는 레포 내부까지 읽고 두 가지를 넣었습니다(2026-12-22 확인).

| 도구 | 어디에 쓰나 | 로컬 실행 | 판단 |
| --- | --- | --- | --- |
| [Open Ontologies](https://github.com/fabio-rovai/open-ontologies) (MIT) | graph.ttl이 바뀌면 pytest에서 도는 KB 검사. 이 레포에는 graph.ttl 검사가 없어서 SHACL(pyshacl)도 새로 씀. 닫힌 세계 어휘 검사(vocab\_check)는 MCP 서버 없이 Python 함수로 부름. 지어낸 관계는 SHACL의 sh:closed로도 잡히고, vocab\_check가 더 잡는 것은 지어낸 클래스(docs/RESULTS.md의 KB 검사) | LLM이 없는 Rust 바이너리, 또는 pip으로 설치하는 open-ontologies-lite | 적용 (1단계 완료 뒤 5단계 전에 추가) |
| [Ontology Anything](https://github.com/gogoymh/ontology-anything) (Apache 2.0, v0.1.0) | 원문 인용을 찾은 사실만 남기는 추출기. OWL/SHACL 스키마를 받아 Turtle로 내보냄. kb\_build와 추출 품질을 비교하는 실험에 씀 | Ollama 연결 지원. 공개 성능은 Gemini 3 Flash와 Jev로 잰 값이라 로컬 9B 성능은 직접 재야 함 | 적용 (6단계 비교 실험) |

Microsoft Ontology Playground는 Turtle을 읽지 못해 README용 스키마 그림 정도로만 쓸 수 있고, NVIDIA Auto Ontology, HelixDB Foundry, Databricks Unity Ontology는 각각 DB/SQL, 자체 그래프 DB, Unity Catalog를 전제로 해 제외합니다.

OpenAI(gpt-4o-mini, text-embedding-3-small)와 Tavily 의존은 제외합니다. 피드백 메모리는 Milvus(Docker 컨테이너 3개) 대신 파일 하나짜리 저장소(예: SQLite)로 충분합니다. 저장할 양이 수백 건 수준이기 때문입니다.

## 단계별 계획

0단계부터 3단계까지가 핵심이고, 4단계부터는 시간이 될 때 하나씩 붙입니다. 단계마다 README에 결과 표 하나를 남기고 끝나기 때문에, 어느 단계에서 멈춰도 포트폴리오로 쓸 수 있습니다. 기간은 하루 2\~3시간 작업을 가정한 대략의 추정입니다.

1. **0단계, 새 레포와 재현 (약 1주):** 새 레포를 만들고 ontology-llm-wiki의 kb/와 조회/점검 코드를 패키지로 가져옵니다. 완료 기준은 기존 kb\_ask가 판정 질문 19개에서 같은 답을 내는 것이고, 이 답을 회귀 테스트로 고정합니다.
2. **1단계, MCP 도구 서버 (약 1주):** 조회 함수를 도구 5개로 노출합니다(관계 조회, 결과 순위, 두 방법 비교, 위키 읽기, 원문 표 행 대조). 반환은 Pydantic 모델로 적습니다. 완료 기준은 MCP를 거쳐도 0단계와 같은 답이 나오는 것입니다. 1단계 완료 뒤 5단계 전에 추가 작업으로 Open Ontologies를 붙여 graph.ttl이 바뀔 때마다 SHACL 검사와 닫힌 세계 어휘 검사를 돌리고, 기존 pyshacl만 쓴 경우보다 더 잡아낸 오류가 있는지 기록합니다.
3. **2단계, 의도 Router (1\~2주):** 의도 5개(관계, 비교, 설명, 범위 밖, 모호)에 한국어 예시 질문을 의도별 30\~50개 만들고, 임베딩 분류, 확신 임계값, LLM 분류, 되묻기 순서로 짭니다. 완료 기준은 따로 떼어 둔 질문에서 라우팅 정확도와 되묻기 비율 표입니다.
4. **3단계, 의도별 에이전트와 Verifier (약 2주):** LangGraph 하위 그래프 3개와 Verifier를 만들고, 재시도 2회, 재분류 1회, 실패 경로를 넣습니다. 완료 기준은 기존 단일 단계 kb\_ask와의 비교 표입니다(아래 평가 계획).
5. **4단계, 피드백 메모리 (약 1주):** Verifier가 잡은 실패 유형(다른 분할의 수치를 씀, 기준값 누락 등)을 저장하고 다음 답 작성 때 넣습니다. 완료 기준은 따로 떼어 둔 질문에서 같은 유형의 실패가 줄었는지입니다.
6. **5단계, 한국어 tool calling finetuning (2\~3주):** 실제 도구 스키마와 지식 베이스의 이름으로 한국어 질문과 정답 호출을 코드로 만듭니다. 한글 값과 영어 고유명사가 섞이게 하고, Router 예시와 겹치지 않게 나눕니다. Qwen3.5 9B를 QLoRA로 먼저 학습해 파이프라인을 만들고, 12GB에 맞는 Qwen4 모델이 나오면 같은 데이터로 바꿔 학습합니다. llama.cpp에서 어댑터를 켜고 끄며 비교합니다. 결과: 학습 전 기준선을 잰 결과 프롬프트에 읽는 법과 방법 이름을 덧붙이고 코드로 보정하면 봉인 160문제의 질의 정확이 0.94라, 미리 정한 기준(0.90)에 따라 finetuning은 하지 않고 그 방법을 에이전트에 넣었습니다(README 5단계).
7. **6단계, 도구 검색과 추출 비교 실험 (1\~2주):** xLAM 도구를 방해용으로 섞어 도구 수를 5개, 50개, 200개로 늘리고, RAG-Agent-Demo의 하이브리드 도구 검색이 있을 때와 없을 때 도구 선택 정확도를 비교합니다. 또 Ontology Anything을 로컬 9B로 돌려 33편에서 관계를 다시 추출하고, 기존 사람 판정 항목으로 kb\_build와 관계 정밀도/재현율을 비교합니다.
8. **7단계, 화면과 정리 (약 1주):** kb\_ui에 라우팅 결과, 에이전트 단계, Verifier 판정, 재시도 기록을 보여 주고 README와 데모 GIF를 정리합니다.

전체는 대략 10\~12주입니다. 시간이 부족하면 0\~3단계와 7단계만으로도 "의도 라우팅, 도구 호출, 코드 검증을 갖춘 로컬 에이전트"라는 완결된 결과가 나옵니다.

## 평가 계획

평가는 층마다 따로 잽니다. 그래야 전체 답이 나아졌을 때 Router, 도구 호출, Verifier 중 어디 덕분인지 말할 수 있습니다. 모든 차이는 기존 프로젝트처럼 질문 단위 부트스트랩 95% 구간으로 보고합니다.

| 대상 | 데이터 | 지표 | 비교 조건 |
| --- | --- | --- | --- |
| Router | 의도별 한국어 질문, 학습용과 평가용을 나눔 | 정확도, 혼동행렬, 되묻기 비율, 되묻지 않아도 됐던 비율, 지연 시간 | 임베딩만 / 임베딩 + LLM 보완 / LLM만 |
| 도구 호출 | 지식 베이스 도구 기준 한국어 질문과 정답 호출(코드로 생성) | 도구명 일치, 인자 정확도(정답만 / 허용값 포함), 한글 값 소실 비율 | 베이스 / LoRA / 이름 잇기(names.py) 보정 유무 |
| Verifier | 기존 사람 판정 항목(맞음/틀림 라벨이 있음) | 틀린 항목을 잡은 비율, 맞는 답을 잘못 반려한 비율, 불필요한 재시도 비율 | 코드 검사만 / 코드 + 판단 모델 |
| 전체 답 | 기존 판정 질문 19개, 그 한국어판, 새 다단계 질문(정답은 SPARQL로 코드가 계산) | 정밀도, 재현율(원문 인용을 강제한 LLM 판정 + 일부 사람 판정), 한자 섞임 비율 | 기존 단일 단계 kb\_ask / 에이전트 / 에이전트 + Verifier / + LoRA / 어려운 질문만 Qwen4-35B |
| 비용 | 위 질문 전체 | 질문당 지연 시간, LLM 호출 수, 토큰, 재시도 횟수 | 위와 같음 |

새 다단계 질문의 예는 “CLIP4Clip과 비교한 논문 중 MSR-VTT R@1이 가장 높은 방법은?”입니다. 그래프에 관계와 수치가 모두 있어 정답을 코드로 만들 수 있고, 단일 단계 kb\_ask로는 풀 수 없어 에이전트의 효과가 가장 잘 드러납니다.

검증 층은 거꾸로 해가 될 수도 있습니다. [Jev 논문](https://arxiv.org/pdf/2611.39088)은 같은 검증 단계가 약한 모델에는 도움이 되고 강한 모델에는 점수를 낮춘 사례와, 반려가 불필요한 수정을 부른 사례를 보고했습니다. 그래서 "맞는 답을 잘못 반려한 비율"을 꼭 따로 잽니다. 같은 논문에서 이득의 상당 부분이 판단 모델이 아니라 코드 재계산 단계에서 나왔다는 결과도 있어, 코드 검사만 쓴 조건을 비교 기준으로 둡니다.

## 정한 것과 남은 질문

정한 것

- **의사결정 모델:** Jev는 API 비용이 들어 쓰지 않고, Jev와 비슷한 공개 모델을 쓰려고 했습니다. 처음 1순위는 Decision 1.0 소형이었지만 Ollama에서 바로 쓸 수 있는 d1 3B와 Nemotron 3.5 Decision 8B를 비교했고, 결과에 따라 Router는 임베딩 + 9B를 유지합니다(2026-12-24).
- **논문 묶음:** 기존 video retrieval 33편을 그대로 쓰고, 기존 판정 자산을 재사용합니다.
- **finetuning 모델:** Qwen4 계열을 목표로 합니다. 지금 공개된 Qwen4는 35B-A3B 하나라 12GB에서는 학습이 어렵기 때문에, 파이프라인은 Qwen3.5 9B로 먼저 만들고 모델만 교체할 수 있게 짭니다. 답 작성은 직접 측정한 Qwen4-35B-A3B IQ2\_M을 어려운 질문에만 씁니다. 5단계에서 질의 고르기 finetuning은 하지 않기로 했습니다(README 5단계). 학습 파이프라인은 finetune/에 남깁니다.

남은 질문

- **35B와 다른 모델의 메모리 공유:** 35B를 띄운 동안에는 RAM 2.5GB, VRAM 493MB만 남아 의사결정 모델과 bge-m3를 함께 올리기 어렵습니다. 어려운 질문 때만 35B로 바꿔 올리는 방식(처음 로딩 75초)과, 세션 단위로 무거운 모드를 켜는 방식 중 하나를 골라야 합니다. 저는 데모에는 세션 단위 전환이 낫다고 봅니다.
- **외부 검색 허용 여부:** 완전 로컬로 두면 설명이 단순합니다. 문헌 탐색 의도(arXiv/웹 검색)를 넣으면 쓸모는 커지지만 평가가 어려워집니다.
- **새 레포 이름:** 예를 들어 paper-research-agent 같은 이름이면 무엇을 하는지 바로 보입니다.

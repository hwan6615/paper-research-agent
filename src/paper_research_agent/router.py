"""의도 Router: 한국어 질문 하나를 의도 다섯 개 중 하나로 보냅니다(정의는 docs/ROUTER.md).

순서: 1) bge-m3 임베딩으로 예시 질문과 비교(싸고 빠름)
      2) 1위 점수와 1, 2위 차이가 모두 임계값 이상이면 그대로 보냄
      3) 아니면 로컬 LLM이 구조화 출력(의도 하나와 확신 정도)으로 분류
      4) 그래도 확신이 낮거나 모호이면 되묻기, 범위 밖이면 거절

비교 조건(mode): embedding(임베딩만) / hybrid(임베딩 + LLM 보완) / llm(LLM만).
embedding 조건에는 보완할 LLM이 없어, 확신이 낮으면 바로 되묻습니다.
"""
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import llm
from .kbdefs import ROOT

INTENTS = ("relation", "comparison", "explanation", "out_of_scope", "ambiguous")
LABEL_KO = {"relation": "방법 사이의 관계(비교, 기반)", "comparison": "실험 수치와 순위 비교",
            "explanation": "방법이나 논문의 설명", "out_of_scope": "범위 밖", "ambiguous": "모호"}
SEED = ROOT / "data" / "router" / "seed.txt"
TEST = ROOT / "data" / "router" / "test.txt"
TEST2 = ROOT / "data" / "router" / "test2.txt"

REJECT_TEXT = "이 시스템은 비디오 검색 논문 33편의 관계, 실험 수치, 방법 설명만 답합니다. 그 밖의 질문은 도와드리기 어렵습니다."


def ask_back_text() -> str:
    """되묻는 말. 코드가 고정된 문장으로 만듭니다(모델이 만들지 않음)."""
    options = "\n".join(f"{n}) {LABEL_KO[i]}" for n, i in enumerate(("relation", "comparison", "explanation"), 1))
    return ("질문의 뜻을 정확히 알기 어렵습니다. 방법 이름과 데이터셋을 함께 적어 주시거나, 다음 중 무엇을 알고 싶은지 알려 주세요.\n"
            + options)


def load_questions(path: Path = SEED) -> list:
    """[{'intent', 'split', 'question'}]. '# intent:', '# split:' 줄 아래 한 줄에 한 질문."""
    found, intent, split = [], None, None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# intent:"):
            intent = line.split(":", 1)[1].strip()
        elif line.startswith("# split:"):
            split = line.split(":", 1)[1].strip()
        elif line.startswith("#"):
            continue
        else:
            if intent not in INTENTS or not split:
                raise ValueError(f"의도나 분할 없이 질문이 나왔습니다: {line}")
            found.append({"intent": intent, "split": split, "question": line})
    return found


def dot(a: list, b: list) -> float:
    return sum(x * y for x, y in zip(a, b))


class EmbeddingClassifier:
    """질문과 예시 질문의 코사인 유사도(bge-m3 임베딩은 길이 1로 정규화되어 내적과 같음)로 의도를 고릅니다.
    의도의 점수는 그 의도 예시 중 가장 비슷한 k개의 평균입니다(k=1이면 최댓값)."""

    def __init__(self, exemplars: list, embed: Callable = llm.embed, k: int = 1):
        self.k = k
        self.embed = embed
        self.exemplars = exemplars
        vectors = embed([e["question"] for e in exemplars])
        self.by_intent = {i: [v for v, e in zip(vectors, exemplars) if e["intent"] == i] for i in INTENTS}
        missing = [i for i, v in self.by_intent.items() if not v]
        if missing:
            raise ValueError(f"예시가 없는 의도: {missing}")

    def scores(self, vector: list) -> dict:
        out = {}
        for intent, vs in self.by_intent.items():
            top = sorted((dot(vector, v) for v in vs), reverse=True)[:self.k]
            out[intent] = sum(top) / len(top)
        return out

    def classify_vector(self, vector: list) -> dict:
        s = self.scores(vector)
        ranked = sorted(s.items(), key=lambda kv: -kv[1])
        return {"intent": ranked[0][0], "score": ranked[0][1], "margin": ranked[0][1] - ranked[1][1], "scores": s}

    def classify(self, question: str) -> dict:
        return self.classify_vector(self.embed([question])[0])


LLM_SYSTEM_V1 = (
    "You route one Korean question to exactly one intent for a system that answers questions about 33 video retrieval "
    "papers (a knowledge graph of methods, results and relations, plus a wiki of the papers).\n"
    "Intents:\n"
    "- relation: asks which methods or papers compare against, or build on, a NAMED method (e.g. 'Which papers compare against X?').\n"
    "- comparison: asks about experimental numbers (R@1, R@5, R@10) or their ranking; one method's number also counts "
    "(e.g. 'Which method is best on D?', 'What is X's R@1?').\n"
    "- explanation: asks how a method works or what a paper does.\n"
    "- out_of_scope: not about querying video retrieval papers at all (weather, code, other fields, translation, "
    "questions about this system, web search requests).\n"
    "- ambiguous: about video retrieval papers, but the method, dataset or what is asked is missing, so no tool can be "
    "chosen (e.g. 'Which is best?', 'Tell me about X', references to an earlier turn like 'that method').\n"
    "A paper question about a method you do not know is still relation, comparison or explanation by its form.\n"
    "Give the intent and your confidence: high if the question clearly fits one intent, low if it could fit two or more.")
LLM_SHOTS_V1 = (("CAMoE와 비교한 논문에는 어떤 것이 있어?", "relation"), ("YouCook2에서 R@1이 가장 높은 방법은 뭐야?", "comparison"),
             ("COTS는 어떻게 동작하는 방법이야?", "explanation"), ("오늘 서울 날씨 어때?", "out_of_scope"),
             ("성능이 제일 좋은 방법이 뭐야?", "ambiguous"))
# v2: 3-3b에서 본 오류(관계 질문 '무엇을 기반으로 만들어졌어?'를 설명으로 읽음)를 고친 프롬프트. v1은 전후 비교용으로 남김
LLM_SYSTEM = (
    "You route one Korean question to exactly one intent for a system that answers questions about 33 video retrieval "
    "papers (a knowledge graph of methods, results and relations, plus a wiki of the papers).\n"
    "Intents:\n"
    "- relation: asks how methods relate to each other, about a NAMED method: which methods or papers compare against it or "
    "build on it (e.g. 'Which papers compare against X?'), or which methods it compares against, builds on or is based on "
    "(e.g. 'What is X based on?', 'What did X build on?').\n"
    "- comparison: asks about experimental numbers (R@1, R@5, R@10) or their ranking; one method's number also counts "
    "(e.g. 'Which method is best on D?', 'What is X's R@1?').\n"
    "- explanation: asks how a method works or what a paper does (not which other methods it is based on or compared with).\n"
    "- out_of_scope: not about querying video retrieval papers at all (weather, code, other fields, translation, "
    "questions about this system, web search requests).\n"
    "- ambiguous: about video retrieval papers, but the method, dataset or what is asked is missing, so no tool can be "
    "chosen (e.g. 'Which is best?', 'Tell me about X', references to an earlier turn like 'that method').\n"
    "A paper question about a method you do not know is still relation, comparison or explanation by its form.\n"
    "Give the intent and your confidence: high if the question clearly fits one intent, low if it could fit two or more.")
LLM_SHOTS = (("CAMoE와 비교한 논문에는 어떤 것이 있어?", "relation"), ("ClipBERT는 무엇을 바탕으로 만들어졌어?", "relation"),
             ("YouCook2에서 R@1이 가장 높은 방법은 뭐야?", "comparison"),
             ("COTS는 어떻게 동작하는 방법이야?", "explanation"), ("오늘 서울 날씨 어때?", "out_of_scope"),
             ("성능이 제일 좋은 방법이 뭐야?", "ambiguous"))
LLM_SCHEMA = {"type": "object", "properties": {"intent": {"type": "string", "enum": list(INTENTS)},
                                               "confidence": {"type": "string", "enum": ["high", "low"]}},
              "required": ["intent", "confidence"]}


PROMPTS = {"v1": (LLM_SYSTEM_V1, LLM_SHOTS_V1), "v2": (LLM_SYSTEM, LLM_SHOTS)}


def llm_classify(question: str, chat: Callable = llm.chat, prompt: str = "v2") -> dict:
    system, shots_list = PROMPTS[prompt]
    shots = "\n".join(f"Question: {q}\nIntent: {i}" for q, i in shots_list)
    user = f"# Examples\n{shots}\n\n# Question\n{question}"
    return json.loads(chat(system, user, schema=LLM_SCHEMA, num_predict=64)["text"])


# 되묻기 전에 조회할 것이 있는지 다시 봅니다. 고를 수 있는 것은 질문에 실제로 있는 이름(코드가 찾음)이 정합니다.
RESOLVE_SYSTEM = (
    "A Korean question goes to a system about 33 video retrieval papers. Choose what the system should do with it.\n"
    "- relation: which methods or papers compare against or build on the named method, or what it compares against or builds on.\n"
    "- comparison: experimental numbers or a ranking on the named dataset or of the named method, including requests such as "
    "'show the results', 'recommend a good one on this dataset' or 'which papers report on it'.\n"
    "- explanation: what the named method or its paper is, does or proposes. Use it when a method is named without saying "
    "what is wanted ('Tell me about X').\n"
    "- topic: a question the text of the papers can answer: which methods use an idea or handle a problem, what a term, metric "
    "or dataset is, or an overview of the field.\n"
    "- ranking: asks which method performs best, or which methods are better than the named one, but names no dataset.\n"
    "- earlier: cannot be understood alone. It points to something said before ('that method', 'the two', 'the one above') or "
    "says too little to know the subject.\n"
    "- out_of_scope: not about video retrieval research.")
RESOLVE_SHOTS = (("RoME 알려줘.", "explanation"), ("VLAB이랑 비교하면 어때?", "earlier"), ("DiDeMo 성능 상위 3개 알려줘", "comparison"),
                 ("MSR-VTT는 어떤 데이터셋이야?", "topic"), ("캡션을 활용하는 방법들은 뭐가 있어?", "topic"), ("R@1이 무슨 뜻이야?", "topic"),
                 ("성능이 제일 좋은 방법이 뭐야?", "ranking"), ("CLIP4Clip보다 좋은 방법 추천해줘", "ranking"), ("그 방법은 무엇을 기반으로 했어?", "earlier"), ("비교해 줘.", "earlier"))
NO_DATASET_TEXT = ('어느 데이터셋의 순위인지 알려 주세요. 데이터셋마다 1위가 다릅니다. 예: "MSR-VTT에서 R@1이 가장 높은 방법은?"\n'
                   "결과가 있는 데이터셋: MSR-VTT, MSVD, LSMDC, DiDeMo, ActivityNet, VATEX 등")
EARLIER_TEXT = ("무엇을 가리키는지 알 수 없습니다. 앞의 대화는 기억하지 못하므로, 방법이나 데이터셋 이름, 알고 싶은 주제를 "
                '질문에 함께 적어 주세요. 예: "X-CLIP은 어떤 방법이야?"')


def resolve_choices(methods: list, datasets: list) -> list:
    if methods:
        return ["relation", "comparison", "explanation"] + ([] if datasets else ["ranking"]) + ["earlier"]
    return ["comparison", "topic", "earlier"] if datasets else ["topic", "ranking", "earlier", "out_of_scope"]


def llm_resolve(question: str, choices: list, chat: Callable = llm.chat) -> str:
    schema = {"type": "object", "properties": {"choice": {"type": "string", "enum": choices}}, "required": ["choice"]}
    shots = "\n".join(f"Question: {q}\nChoice: {c}" for q, c in RESOLVE_SHOTS)
    user = f"# Examples\n{shots}\n\n# Allowed choices\n{', '.join(choices)}\n\n# Question\n{question}"
    return json.loads(chat(RESOLVE_SYSTEM, user, schema=schema, num_predict=32)["text"])["choice"]


# 3-4: 두 번 조회해야 하는 질문(앞 조회의 결과를 뒤 조회가 씀)인지 보고, 그렇다면 실행 순서의 의도를 냅니다.
# 의도 분류와 따로 한 번 더 부릅니다(분류 결과와 2단계의 평가는 그대로 둠).
STEP_INTENTS = ("relation", "comparison", "explanation")
STEPS_SYSTEM = (
    "A Korean question to a system about 33 video retrieval papers may need one lookup or two lookups in order, where the "
    "second lookup uses the result of the first. Give the lookups in the order they must run.\n"
    "Lookup kinds:\n"
    "- relation: which methods or papers compare against or build on a NAMED method, or what a named method compares against "
    "or is based on.\n"
    "- comparison: experimental numbers (R@1, R@5, R@10), a ranking on a dataset, or which methods score higher than a named "
    "method.\n"
    "- explanation: how a method works or what a paper does.\n"
    "Two lookups happen only when the answer of one lookup is the input of the other:\n"
    "- relation then comparison: first find a set of methods by relation to a named method, then ask about numbers or "
    "ranking among them (e.g. 'Among the papers that compared with X, which has the highest R@1 on D?').\n"
    "- comparison then relation: first find a method by numbers or ranking, then ask about its relations (e.g. 'What is the "
    "method with the highest R@1 on D based on?').\n"
    "Everything else is ONE lookup, including: papers that compared with BOTH X and Y (one relation), the numbers of two named "
    "methods side by side (one comparison), and any explanation question.")
STEPS_SHOTS = (
    ("MDMMT-2와 비교한 논문 중 YouCook2에서 R@1이 가장 높은 방법은?", ["relation", "comparison"]),
    ("TGIF에서 R@5가 가장 높은 방법은 무엇을 기반으로 만들어졌어?", ["comparison", "relation"]),
    ("Cap4Video와 비교한 논문에는 뭐가 있어?", ["relation"]),
    ("LSMDC에서 CLIP2TV보다 R@5가 높은 방법은?", ["comparison"]),
    ("CLIP4Clip과 VindLU를 둘 다 비교한 논문은 어떤 게 있어?", ["relation"]),
    ("VLAB은 어떻게 동작하는 방법이야?", ["explanation"]))
STEPS_SCHEMA = {"type": "object", "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": 2,
                                                           "items": {"type": "string", "enum": list(STEP_INTENTS)}}},
                "required": ["steps"]}


def llm_steps(question: str, chat: Callable = llm.chat) -> list:
    """모델이 낸 조회 순서(길이 1이나 2)."""
    shots = "\n".join(f"Question: {q}\nLookups: {json.dumps(i)}" for q, i in STEPS_SHOTS)
    user = f"# Examples\n{shots}\n\n# Question\n{question}"
    return json.loads(chat(STEPS_SYSTEM, user, schema=STEPS_SCHEMA, num_predict=48)["text"])["steps"]


def chain_of(steps: list) -> Optional[list]:
    """서로 다른 두 의도가 이어질 때만 섞인 질문으로 읽습니다(같은 의도 둘이나 한 단계는 하나의 조회 질문)."""
    return list(steps) if len(steps) == 2 and steps[0] != steps[1] else None


@dataclass
class Decision:
    intent: str                  # 최종 의도(되묻기로 끝나면 ambiguous)
    action: str                  # route / ask_back / reject
    source: str                  # embedding / llm
    guess: str = ""              # 되묻기 전에 고른 의도(되묻지 않아도 됐는지 보려고 남김)
    embedding: Optional[dict] = None
    llm: Optional[dict] = None
    llm_calls: int = 0
    seconds: float = 0.0
    message: Optional[str] = None  # 되묻는 말이나 거절하는 말(코드가 만듦)
    steps: list = field(default_factory=list)      # 조회 순서의 의도(route일 때만. 섞인 질문이면 둘, 아니면 [intent])
    steps_raw: Optional[list] = None               # 단계 판정 모델의 원래 출력
    steps_calls: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def needs_llm(mode: str, emb: Optional[dict], min_score: float, min_margin: float) -> bool:
    """LLM을 불러야 하는가: llm 조건은 항상, hybrid는 임베딩이 확신하지 못할 때만, embedding 조건은 부르지 않음."""
    if mode == "llm":
        return True
    return mode == "hybrid" and not (emb["score"] >= min_score and emb["margin"] >= min_margin)


def decide(mode: str, emb: Optional[dict], llm_out: Optional[dict], min_score: float, min_margin: float) -> Decision:
    """판단 규칙(모델 호출 없음). 임계값을 바꿔 가며 평가할 때 같은 규칙을 다시 계산하려고 떼어 두었습니다."""
    if needs_llm(mode, emb, min_score, min_margin):
        guess, source, sure = llm_out["intent"], "llm", llm_out["confidence"] == "high"
    else:
        confident = emb["score"] >= min_score and emb["margin"] >= min_margin
        guess, source, sure = emb["intent"], "embedding", confident  # embedding 조건에서 확신이 낮으면 되묻기
    if not sure or guess == "ambiguous":
        action, intent, message = "ask_back", "ambiguous", ask_back_text()
    elif guess == "out_of_scope":
        action, intent, message = "reject", guess, REJECT_TEXT
    else:
        action, intent, message = "route", guess, None
    return Decision(intent=intent, action=action, source=source, guess=guess, embedding=emb, llm=llm_out,
                    llm_calls=int(llm_out is not None), message=message)


@dataclass
class Router:
    classifier: EmbeddingClassifier
    min_score: float = 0.0       # 임베딩 1위 점수가 이 값 이상이어야 바로 보냄
    min_margin: float = 0.0      # 1위와 2위의 차이가 이 값 이상이어야 바로 보냄
    chat: Callable = field(default=llm.chat)
    prompt: str = "v2"           # LLM 분류 프롬프트 판(v1은 2단계 때 것)

    def route(self, question: str, mode: str = "hybrid", split: bool = False) -> Decision:
        """split=True면 route로 끝난 질문에 한해 조회 순서를 한 번 더 판정합니다(섞인 질문이면 intent는 첫 단계)."""
        began = time.perf_counter()
        emb = None if mode == "llm" else self.classifier.classify(question)
        llm_out = llm_classify(question, self.chat, self.prompt) if needs_llm(mode, emb, self.min_score, self.min_margin) else None
        d = decide(mode, emb, llm_out, self.min_score, self.min_margin)
        if split and d.action == "route":
            d.steps_raw, d.steps_calls = llm_steps(question, self.chat), 1
            chain = chain_of(d.steps_raw)
            d.steps = chain or [d.intent]  # 한 단계로 읽으면 의도는 분류기가 낸 것을 그대로 씀
            d.intent = d.steps[0]
        d.seconds = time.perf_counter() - began
        return d


def build_router(min_score: float, min_margin: float, k: int = 1, splits=("exemplar",), path: Path = SEED,
                 prompt: str = "v2") -> Router:
    exemplars = [q for q in load_questions(path) if q["split"] in splits]
    return Router(EmbeddingClassifier(exemplars, k=k), min_score, min_margin, prompt=prompt)


def main() -> None:
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--mode", default="hybrid", choices=["embedding", "hybrid", "llm"])
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--min-margin", type=float, default=0.0)
    args = parser.parse_args()
    d = build_router(args.min_score, args.min_margin).route(args.question, args.mode)
    print(json.dumps(d.as_dict(), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()

"""하이브리드 도구 검색(6단계). RAG-Agent-Demo의 HybridRetriever를 로컬로 옮긴 것입니다.

점수는 벡터 유사도 0.7 + BM25 0.3입니다(BM25는 질문마다 0~1로 맞춤). 색인은 원본처럼 도구 설명입니다.
원본과 다른 점: 임베딩은 bge-m3이고, 원본의 LLM 재정렬(gpt-4o-mini)은 제외하며, 낱말은 공백 대신 영문/숫자와
한글 덩어리로 끊습니다(한국어 질문에서 'MSVD에서'의 MSVD가 잡히게). rank_bm25 대신 같은 식을 직접 씁니다.
"""
import math
import re
from collections import Counter

VECTOR_WEIGHT = 0.7


def tokens(text: str) -> list:
    return re.findall(r"[a-z0-9]+|[가-힣]+", text.lower())


class BM25:
    def __init__(self, documents: list, k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokens(d)) for d in documents]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.docs)
        df = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log((n - f + 0.5) / (f + 0.5) + 1) for w, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list:
        words = tokens(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            out.append(sum(self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm) for w in words if w in doc))
        return out


def dot(a: list, b: list) -> float:
    return sum(x * y for x, y in zip(a, b))


class Retriever:
    """names와 같은 순서의 설명과 길이 1 벡터를 받습니다. mode: vector 또는 hybrid."""

    def __init__(self, names: list, descriptions: list, vectors: list):
        self.names, self.vectors = list(names), vectors
        self.bm25 = BM25(descriptions)

    def search(self, query: str, vector: list, k: int, mode: str = "hybrid") -> list:
        assert mode in ("vector", "hybrid"), mode
        score = [dot(vector, v) for v in self.vectors]
        if mode == "hybrid":
            words = self.bm25.scores(query)
            low, high = min(words), max(words)
            score = [VECTOR_WEIGHT * s + (1 - VECTOR_WEIGHT) * (w - low) / (high - low + 1e-9)
                     for s, w in zip(score, words)]
        order = sorted(range(len(self.names)), key=lambda i: (-score[i], self.names[i]))
        return [self.names[i] for i in order[:k]]

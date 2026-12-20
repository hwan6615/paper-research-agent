"""로컬 Ollama 모델 호출. 세 조건이 함께 씁니다."""
import json
import time
import urllib.error
import urllib.request

import os


def ollama_base() -> str:
    """OLLAMA_HOST 환경 변수(호스트:포트 또는 http://호스트:포트). 없으면 localhost.
    WSL2(NAT)에서 Windows의 Ollama에 닿으려면 Windows 쪽 주소를 넣습니다(README 참고)."""
    host = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/") or "localhost:11434"
    return host if host.startswith("http") else f"http://{host}"


URL = f"{ollama_base()}/api/chat"
EMBED_URL = f"{ollama_base()}/api/embed"
MODEL = "qwen3.5:9b"
EMBED_MODEL = "bge-m3"
NUM_CTX = 32768
USAGE = {"prompt": 0, "output": 0, "calls": 0}  # 이 프로세스에서 chat이 쓴 토큰과 호출 횟수 누계


class Truncated(RuntimeError):
    """출력이 num_predict에서 잘렸습니다."""


# 서버에 닿지 못하는 오류. 한 논문이나 질문의 실패로 넘기지 말고 실행을 멈춰야 합니다.
CONNECTION_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError)
MAX_CONSECUTIVE_FAILURES = 5


def post(url: str, body: dict, timeout: int, attempts: int = 3) -> dict:
    """서버 오류(5xx)는 다시 시도합니다. 모델을 올리다 GPU 초기화가 실패하는 경우가 있습니다."""
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            if error.code < 500 or attempt == attempts:
                raise RuntimeError(f"Ollama {error.code}: {detail}") from error
            print(f"Ollama {error.code}, retry {attempt}: {detail[:150]}", flush=True)
            time.sleep(10)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            # 서버가 잠시 멈췄거나 응답이 없는 경우. 끝내 안 되면 OSError로 실행이 멈추고 이어서 합니다.
            if attempt == attempts:
                raise
            print(f"Ollama connection problem, retry {attempt}: {error}", flush=True)
            time.sleep(60)


def embed(texts: list, batch: int = 32) -> list:
    """길이 1로 정규화된 임베딩 목록을 돌려줍니다."""
    vectors = []
    for start in range(0, len(texts), batch):
        body = {"model": EMBED_MODEL, "input": texts[start:start + batch], "truncate": False}
        vectors.extend(post(EMBED_URL, body, timeout=600)["embeddings"])
    return vectors


def unload(model: str) -> None:
    """GPU 메모리에서 모델을 내립니다."""
    post(EMBED_URL, {"model": model, "input": [], "keep_alive": 0}, timeout=120)
    time.sleep(5)  # 메모리가 풀리기 전에 다음 모델을 올리지 않도록


def chat(system: str, user: str, *, schema: dict = None, num_predict: int = 1024,
         num_ctx: int = NUM_CTX, think: bool = False) -> dict:
    """temperature 0, seed 0으로 한 번 호출합니다. 입력이나 출력이 잘리면 예외를 냅니다."""
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "think": think,
        "truncate": False,  # 문맥을 넘으면 자르지 말고 오류
        "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    if schema:
        body["format"] = schema
    data = post(URL, body, timeout=1800)

    result = {
        "text": data["message"]["content"],
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "prompt_seconds": data.get("prompt_eval_duration", 0) / 1e9,
        "output_seconds": data.get("eval_duration", 0) / 1e9,
        "total_seconds": data.get("total_duration", 0) / 1e9,
    }
    USAGE["prompt"] += result["prompt_tokens"]
    USAGE["output"] += result["output_tokens"]
    USAGE["calls"] += 1
    if result["prompt_tokens"] + num_predict > num_ctx:
        raise RuntimeError(f'입력이 문맥에 비해 큽니다: {result["prompt_tokens"]} + {num_predict} > {num_ctx}')
    if data.get("done_reason") == "length":
        raise Truncated(f"출력이 {num_predict} 토큰에서 잘렸습니다")
    return result

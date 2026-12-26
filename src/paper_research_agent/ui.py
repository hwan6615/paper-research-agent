"""에이전트에게 묻고, 답이 나온 경로와 근거를 확인하는 화면. 표준 라이브러리만 씁니다.

  kb-ui                    Ollama로 답합니다. http://127.0.0.1:8765
  kb-ui --replay [파일]    저장된 기록만 봅니다(모델 없음). 파일을 주지 않으면 data/agent/ui_examples.jsonl

- 답의 번호나 그래프의 선을 누르면 원문의 표나 위키가 보입니다. 원문(raw/)이 없으면 근거 줄만 보입니다.
- 경로(Router, 질의, 시간)와 검증(시도별 초안, Verifier의 이유)은 에이전트의 기록을 그대로 옮긴 것입니다. 화면이 따로 판정하지 않습니다.
- 이 컴퓨터에서만 열리도록 127.0.0.1에만 엽니다. 질문과 답은 eval/runs/ui.jsonl에 한 줄씩 남깁니다.

ontology-llm-wiki의 kb_ui.py를 에이전트에 맞게 고친 것입니다.
"""
import argparse
import asyncio
import json
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import agents, graph, kb_ask, tables, verifier
from .kbdefs import PARSED, ROOT, RUNS, WIKI, page_body
from .mcp_client import KBClient, plan_to_call

PAGE = Path(__file__).with_name("ui.html")
EXAMPLES = ROOT / "data" / "agent" / "ui_examples.jsonl"
LOG = RUNS / "ui.jsonl"
ARXIV = re.compile(r"\d{4}\.\d{4,5}")
TABLE_REF = re.compile(r"(\d{4}\.\d{4,5}) Table\s*\.?\s*([\dIVX]+)")
MAX_QUESTION = 500

INTENTS = {"relation": "관계", "comparison": "비교", "explanation": "설명", "topic": "주제 검색", "out_of_scope": "범위 밖", "ambiguous": "모호"}
STATUS = {"answered": "검증 통과", "partial": "일부만 답함", "unknown": "답하지 못함", "ask_back": "되묻기",
          "rejected": "범위 밖", "no_metric": "없는 지표", "no_value": "값 없음", "not_found": "없는 이름", "error": "오류"}
NODES = {"route": "의도 판정", "lookup": "첫 조회", "plan": "질의 고르기", "query": "조회", "write": "답 쓰기",
         "verify": "검증", "reclassify": "의도 다시 정하기", "give_up": "확인된 항목만 남기기"}
FAILURES = {
    "answered_without_material": "근거 없이 답함", "dataset_mismatch": "데이터셋이 질문과 다름",
    "direction_mismatch": "검색 방향이 질문과 다름", "metric_mismatch": "지표가 질문과 다름", "empty": "답이 비어 있음",
    "garbled": "글자가 깨짐", "hanja": "한자가 섞임", "method_missing": "방법 이름이 빠짐",
    "method_not_in_question": "질문에 없는 방법으로 조회함", "name_not_in_rows": "조회 결과에 없는 이름",
    "name_not_in_wiki": "위키에 없는 이름", "no_citation": "근거 번호가 없음", "rows_missing": "맞는 방법을 빠뜨림", "wrong_conclusion": "비교한 결론이 값과 다름",
    "number_not_in_material": "근거에 없는 수치",
    "reference_missing": "비교 기준값이 빠짐", "uncited_items": "근거 번호 없는 항목", "unknown_id": "없는 근거 번호",
    "unsupported": "인용한 근거와 맞지 않는 항목", "wiki_not_cited": "위키를 인용하지 않음", "generation_error": "답 생성 실패",
    "judge_no_answer": "질문에 답하지 않음(판단 모델)", "judge_wrong_intent": "의도가 다름(판단 모델)"}
FIXES = {"rewrite": "답을 다시 씀", "replan": "질의부터 다시", "reclassify": "의도부터 다시"}


# ---------- 기록을 화면의 자료로 ----------

def refs_of(source: str) -> list:
    """근거 한 줄에서 (논문, 표 번호) 목록. 같은 표는 한 번만."""
    return [{"paper": p, "table": n} for p, n in dict.fromkeys(TABLE_REF.findall(source))]


def split_answer(answer: str) -> dict:
    """답을 모델이 쓴 본문과 코드가 붙인 것(점검, 비교 기준값, 근거)으로 나눕니다."""
    text, _, tail = answer.partition("\n\nSources\n")
    parts = {"check": [], "reference": []}
    for name, head in (("reference", "\n\nReference values of the asked method"), ("check", "\n\nCheck (added by code)")):
        text, found, block = text.partition(head)
        if found:
            parts[name] = [line[2:] for line in block.split("\n")[1:] if line.startswith("- ")]
    sources = dict(re.findall(r"^\[(W?\d+)\] (.*)$", tail, re.M))
    return {"body": text.strip(), "sources": sources, **parts}


def step_view(t: dict) -> dict:
    """trace 한 줄(노드 하나)을 화면의 단계 하나로."""
    node, detail, ok = t["node"], "", None
    if node == "route":
        steps = t.get("steps") or []
        by = "임베딩으로 판정" if t.get("source") == "embedding" else "모델이 판정"
        detail = f'{" 다음 ".join(INTENTS.get(i, i) for i in steps) or INTENTS.get(t["intent"], t["intent"])}, {by}'
    elif node == "lookup":
        detail = f'{t["tool"]}, 방법 {t["found"]}개를 찾아 다음 질의에 넘김'
    elif node == "plan":
        detail = t["tool"]
        if t.get("model_tool"):
            detail += f' (모델은 {t["model_tool"]}, 코드가 바꿈)'
        elif t.get("corrected"):
            detail += f' (코드가 고침: {", ".join(t["corrected"])})'
    elif node == "query":
        detail = f'결과 {t["rows"]}행, 위키 {t["papers"]}편'
    elif node == "write":
        ok = False if t.get("error") else None
        detail = "생성 실패" if t.get("error") else "모델 없이 코드가 씀" if t.get("by_code") else ("검증 의견을 보고 다시 씀" if t.get("rewrite") else "")
    elif node == "verify":
        ok = t["passed"]
        detail = "통과" if ok else ", ".join(FAILURES.get(k, k) for k in dict.fromkeys(t["failures"]))
    elif node == "reclassify":
        detail = f'{INTENTS.get(t["from_intent"], "")}에서 {INTENTS.get(t["to_intent"], "")}(으)로'
    elif node == "give_up":
        detail = f'{t["kept"]}개 남김, {t["dropped"]}개 제외'
    return {"node": node, "label": NODES.get(node, node), "detail": detail, "ok": ok, "seconds": t["seconds"],
            "llm_calls": t["llm_calls"]}


def call_view(plan: dict, entities=None) -> dict:
    """질의(plan)와 그 질의가 부르는 MCP 도구. entities는 앞 조회가 넘긴 방법입니다."""
    call = plan_to_call({**plan, **({"method": entities[0]} if entities else {})})
    args = {k: v for k, v in (call[1] if call else {}).items() if v is not None}
    if entities and len(entities) > 1:
        args["method"] = " / ".join(entities)
    if "among" in args:
        args["among"] = f'앞 조회가 찾은 {len(args["among"])}개'
    return {"query": plan["tool"], "tool": call[0] if call else "", "args": args}


def attempts_view(record: dict) -> list:
    """시도마다 초안과 Verifier의 판정. 다음 초안에서 없어진 줄과 앞 초안에 없던 줄을 표시합니다."""
    drafts, out = record["drafts"], []
    lines = [[x for x in verifier.model_body(d["answer"] or "").split("\n") if x.strip()] for d in drafts]
    for n, (draft, verdict) in enumerate(zip(drafts, record["verdicts"])):
        before = set(lines[n - 1]) if n else None
        after = set(lines[n + 1]) if n + 1 < len(drafts) else None
        out.append({
            "passed": verdict["passed"], "error": draft.get("error", ""),
            "failures": [{"label": FAILURES.get(f["kind"], f["kind"]), "detail": f["detail"], "fix": FIXES.get(f["fix"], f["fix"])}
                         for f in verdict["failures"]],
            "lines": [{"text": x, "mark": "gone" if after is not None and x not in after else
                       "new" if before is not None and x not in before else ""} for x in lines[n]]})
    return out


def view(kb: kb_ask.KnowledgeBase, record: dict) -> dict:
    """기록 하나를 화면이 그릴 자료로 바꿉니다. 모델은 부르지 않습니다."""
    answer = split_answer(record["answer"])
    out = {"question": record["question"], "status": record["status"],
           "status_label": STATUS[record["status"]] + (f' (재시도 {record["attempts"]}번)' if record.get("attempts") else ""),
           "answer": answer, "seconds": record["seconds"], "llm_calls": record["llm_calls"], "at": record.get("at", ""),
           "steps": [step_view(t) for t in record["trace"]], "calls": [], "attempts": [], "notes": [], "every": {}, "refs": {},
           "hints": {}, "wiki": {}, "graph": ""}
    if not record["drafts"]:  # 되묻기와 범위 밖은 조회하지 않습니다
        return out
    chain, last = record.get("chain") or {}, record["drafts"][-1]
    entities = chain.get("found") if chain.get("first") == "comparison" else None
    if chain:
        out["calls"].append({**call_view(chain["plan"]), "found": chain["found"]})
    for draft in record["drafts"]:
        call = call_view(draft["plan"], entities)
        if call not in out["calls"]:  # 답만 다시 쓴 시도는 질의가 같습니다
            out["calls"].append(call)
    given, pages = last["given"], last["pages"]
    # 그래프에는 답이 인용하지 않은 행도 나오므로 모든 행의 근거를 보냅니다
    every = {str(n): kb_ask.source_of(r) for n, r in enumerate(given, 1)}
    every.update({w: f"wiki page of {paper}" for w, paper in pages.items()})
    for n, row in enumerate(given, 1):  # 원문 표에서 칠할 행의 단서: 결과 행은 수치, 관계 행은 논문에 쓰인 이름
        evidence = row.get("evidence")
        evidence = " ".join(evidence) if isinstance(evidence, list) else str(evidence or "")
        out["hints"][str(n)] = {"values": [f"{row[m]:g}" for m in (*kb_ask.METRICS, *kb_ask.RANK_METRICS) if row.get(m) is not None],
                                "written": re.findall(r"written as ([^)]+)\)", evidence), "setting": row.get("setting") or ""}
    plan = {**last["plan"], **({"method": entities[0]} if entities else {})}
    drawn = None if entities and len(entities) > 1 else graph.answer_graph(kb, plan, given, answer["sources"])
    out.update(attempts=attempts_view(record), notes=last["notes"], every=every, wiki=pages,
               refs={i: refs_of(s) for i, s in every.items()}, graph=graph.svg(drawn))
    return out


def table_of(paper: str, number: str) -> dict:
    """원문에서 표 하나. 원문은 커밋하지 않으므로 없을 수 있습니다."""
    path = PARSED / f"{paper}.md"
    if not path.exists():
        return {"caption": "", "rows": [], "missing": True}
    found = next((t for t in tables.tables(path.read_text(encoding="utf-8")) if t["number"] == number), None)
    return {"caption": found["caption"] if found else "", "rows": found["rows"] if found else [], "missing": False}


def wiki_of(paper: str) -> str:
    path = WIKI / "papers" / f"{paper}.md"
    return page_body(path.read_text(encoding="utf-8")) if path.exists() else ""


# ---------- 에이전트 실행 ----------

def record_of(out: dict) -> dict:
    """agent.ask의 결과에서 저장할 것만. 위키 본문이 든 material은 제외합니다."""
    keep = ("question", "status", "intent", "answer", "decision", "chain", "verdicts", "trace", "seconds", "llm_calls", "tokens")
    return {"at": time.strftime("%Y-%m-%d %H:%M"), **{k: out.get(k) for k in keep}, "attempts": out.get("attempts", 0),
            "kept_items": out.get("kept_items"), "dropped_items": out.get("dropped_items"),
            "drafts": [{k: v for k, v in d.items() if k != "material"} for d in out["drafts"]]}


class Live(threading.Thread):
    """에이전트를 한 스레드에서 돌립니다. MCP 세션은 연 곳에서 닫아야 하고 모델은 하나뿐이라, 질문은 차례로 처리합니다."""

    def __init__(self, make_agent=lambda client: agents.open_agent(client, chain=True), log: Path = LOG):
        super().__init__(daemon=True)
        self.make_agent, self.log = make_agent, log
        self.loop, self.jobs, self.ready = None, None, threading.Event()

    def ask(self, question: str):
        """(종류, 내용)을 차례로 냅니다: step이 여러 번, 마지막에 done(기록)이나 error(문장)."""
        events = queue.Queue()
        self.ready.wait()
        self.loop.call_soon_threadsafe(self.jobs.put_nowait, (question, events))
        while True:
            kind, value = events.get()
            yield kind, value
            if kind != "step":
                return

    def run(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        from .mcp_server import mcp
        async with KBClient(mcp) as client:
            agent = None
            # asyncio.to_thread로 기다리면 그 스레드가 프로그램이 끝나는 것을 막으므로 이벤트 루프의 큐를 씁니다
            self.loop, self.jobs = asyncio.get_running_loop(), asyncio.Queue()
            self.ready.set()
            while True:
                question, events = await self.jobs.get()
                try:
                    agent = agent or await self.make_agent(client)  # Ollama가 꺼져 있었으면 다음 질문에서 다시 엽니다
                    out = await agent.ask(question, on_step=lambda t: events.put(("step", t)))
                    record = record_of(out)
                    with self.log.open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    events.put(("done", record))
                except OSError as error:  # 연결 실패(URLError, ConnectionError, TimeoutError)
                    events.put(("error", f"Ollama에 연결하지 못했습니다. Ollama가 켜져 있는지, OLLAMA_HOST가 맞는지 확인하세요. ({error})"))
                except Exception as error:  # 화면이 멈추지 않게 이유를 보여 주고 다음 질문을 받습니다
                    events.put(("error", f"{type(error).__name__}: {error}"[:300]))


# ---------- 서버 ----------

def read_records(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, records: list, live=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.records, self.live, self.kb = records, live, kb_ask.KnowledgeBase()


class Handler(BaseHTTPRequestHandler):
    def send(self, status: int, body, kind: str = "application/json") -> None:
        data = (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self) -> bool:
        """다른 사이트가 이름만 바꿔 이 서버에 묻지 못하게 Host를 확인합니다."""
        return (self.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error": "forbidden"})
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        paper, number = query.get("paper", ""), query.get("number", "")
        if url.path == "/":
            return self.send(200, PAGE.read_text(encoding="utf-8"), "text/html")
        if url.path == "/state":
            return self.send(200, {"live": self.server.live is not None, "records": [
                {"question": r["question"], "status": r["status"], "label": STATUS[r["status"]], "attempts": r["attempts"],
                 "chain": bool(r.get("chain"))} for r in self.server.records]})
        if url.path == "/record" and number.isdecimal() and int(number) < len(self.server.records):
            return self.send(200, view(self.server.kb, self.server.records[int(number)]))
        # 파일 경로에 들어가는 값은 형식을 확인합니다
        if url.path == "/table" and ARXIV.fullmatch(paper) and re.fullmatch(r"[\dIVX]+", number):
            return self.send(200, table_of(paper, number))
        if url.path == "/wiki" and ARXIV.fullmatch(paper):
            return self.send(200, {"text": wiki_of(paper)})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        """질문을 받아 단계가 끝날 때마다 JSON 한 줄씩 보냅니다."""
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.send(403, {"error": "forbidden"})
        if urlparse(self.path).path != "/ask" or not self.server.live:
            return self.send(404, {"error": "not found"})
        try:
            question = str(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))["question"]).strip()
        except (ValueError, KeyError, TypeError):
            question = ""
        if not question or len(question) > MAX_QUESTION:
            return self.send(400, {"error": f"질문은 1자에서 {MAX_QUESTION}자까지입니다"})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()
        for kind, value in self.server.live.ask(question):
            value = step_view(value) if kind == "step" else view(self.server.kb, value) if kind == "done" else value
            try:
                self.wfile.write((json.dumps({"type": kind, "value": value}, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except ConnectionError:  # 창을 닫음. 돌던 질문은 끝까지 돌고 기록에 남습니다
                return

    def log_message(self, *args):  # 요청마다 찍히는 줄은 생략
        pass


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--replay", nargs="?", type=Path, const=EXAMPLES, metavar="FILE",
                        help="저장된 기록만 봅니다(모델 없음)")
    args = parser.parse_args()
    live = None
    if not args.replay:
        live = Live()
        live.start()
    server = Server(args.port, read_records(args.replay or EXAMPLES), live)
    print(f"http://127.0.0.1:{args.port}  (Ctrl+C로 끝냅니다)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

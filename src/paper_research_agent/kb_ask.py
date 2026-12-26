"""검색 시스템(얇은 버전)에 질문합니다: 질의 고르기 -> 그래프 질의(SPARQL) -> 위키 페이지와 함께 답.

사용: uv run python -m paper_research_agent.kb_ask "질문"            답과 근거를 출력
      uv run python -m paper_research_agent.kb_ask --file 질문.txt   한 줄에 한 질문, eval/runs/kb_ask.jsonl에 저장

모델 호출은 질문당 두 번입니다(질의 고르기, 답 쓰기). 질의 실행과 이름 맞추기는 코드가 합니다.
"""
import argparse
import json
import re
import time

from rdflib import Graph, Literal

from . import llm, names, near, rank_metrics
from .kbdefs import KB, KBN, METRICS, RANK_METRICS, RUNS, WIKI, dataset_node, node, page_body

TOOLS = {
    "results": ("the reported results of a method, optionally on one dataset; also for a question that compares two "
                "named methods (give the second method as other_method)"),
    "higher_than": "methods whose reported result on a dataset is higher than a given method's",
    "best": "methods ranked by a metric on a dataset",
    # 관계는 방향마다 따로 둡니다. 두 방향을 함께 주면 답이 한 목록으로 섞었습니다.
    # 질문의 낱말과 겹치는 이름(compares_against)은 9B 모델이 방향과 관계없이 골라, 역할로 이름을 붙였습니다.
    "methods_built_on_method": "X is the base; others build on X. e.g. 'Which methods build on X?'",
    "bases_of_method": "X builds on others. e.g. 'What does X build on?', 'What is X based on?'",
    "papers_using_method_as_baseline": ("X is the baseline; other papers compare against X. e.g. 'Which papers "
                                        "compare against X?', 'Which methods compare against X?'"),
    "baselines_of_method": ("X's own paper compares X against others. e.g. 'What does X compare against?', "
                            "'What baselines does X use?'"),
    "describe": "how a method works or what a paper does (no table lookup)",
}
# 질의 이름 -> (그래프의 관계, 주어진 방법으로 들어오는 쪽인지)
RELATIONS = {"methods_built_on_method": ("builds_on", True), "bases_of_method": ("builds_on", False),
             "papers_using_method_as_baseline": ("compared_with", True),
             "baselines_of_method": ("compared_with", False)}
PLAN_SYSTEM = ("You turn a question about video retrieval research into one knowledge base query. "
               "Choose the tool that answers it and fill the arguments from the question.")
ANSWER_SYSTEM = (
    "You answer questions about video retrieval research using only the given knowledge base rows and wiki "
    "pages. Each row has a number id and each wiki page has an id such as W1. After every fact you use, write the "
    "id of the row or page it comes from in square brackets, for example [3] or [W1]; for a list, put the id after "
    "each item. Write only ids, not table numbers or quotes; the sources are attached to your answer afterwards. "
    "When you compare results from different test splits or settings, note that they are not directly comparable. "
    "If a row you use has a warning, mention it. If the given material does not contain the answer, say that you do not know.")
MAX_ROWS = 60


def score(row: dict, metric: str) -> float:
    """클수록 좋은 값. MdR, MnR은 정답의 순위라 낮을수록 좋아 부호를 뒤집습니다."""
    return -row[metric] if metric in RANK_METRICS else row[metric]


def coverage_note(metric: str, direction: str, have: int, total: int) -> str:
    return f"{metric} is reported by {have} of the {total} papers with {direction} results on this dataset; the others are not ranked"


def coverage_in(notes: list):
    """메모에서 (지표를 보고한 논문 수, 그 데이터셋의 논문 수). 없으면 None. 답에 붙이는 안내를 코드가 만들 때 씁니다."""
    found = next((m for n in notes for m in [re.search(r"is reported by (\d+) of the (\d+) papers", n)] if m), None)
    return (int(found[1]), int(found[2])) if found else None


NOT_STATED = "split not stated"


def msrvtt_group(text: str):
    """MSR-VTT의 시험 분할. 논문마다 1k-A, Test-1k-A, 1K validation set, training-9k / test 1k-A처럼 다르게 적습니다."""
    t = text.lower()
    if "clean" in t:
        return "full clean"
    if re.search(r"1\s*k[\s\-]?b", t):
        return "1k-B"
    if re.search(r"mv[\s\-]?test", t):
        return "MV-test"
    if "full" in t:  # full(7k)는 full 분할
        return "full"
    if re.search(r"7\s*k", t):  # Training-7K, 7K split: 7k로 학습하고 1k-A로 시험
        return "1k-A test, 7k training"
    if re.search(r"1\s*k|9\s*k", t):
        return "1k-A"
    return None


def split_group(dataset: str, split: str, name: str, setting: str):
    """직접 비교할 수 있는 결과끼리 묶는 이름. 분할이 갈리지 않는 데이터셋은 None.
    분할 칸을 먼저 보고, 비어 있으면 논문에 적힌 데이터셋 이름(MSR-VTT full split)을 봅니다."""
    if re.search(r"zero[\s\-]?shot", f"{split} {setting}", re.I):
        return "zero-shot"
    if dataset == "msrvtt":
        return next((g for g in (msrvtt_group(split), msrvtt_group(name)) if g), NOT_STATED)
    if dataset in ("mscoco", "flickr30k"):
        found = next((m for m in (re.search(r"([15])\s*k", t, re.I) for t in (split, name)) if m), None)
        return f"{found.group(1)}K test" if found else NOT_STATED
    return None


def rank_by_split(rows: list, metric: str, per_group: int = None) -> tuple:
    """분할 묶음마다 따로 순위를 매깁니다. (행, 메모). 묶음이 없으면 그대로 상위 15행.
    묶음마다 줄 행 수는 15행을 묶음 수로 나눈 몫(최소 5)입니다."""
    rows = sorted(rows, key=lambda r: -score(r, metric))
    if not any(r.get("split_group") for r in rows):
        return rows[:15], []
    groups = {}
    for r in rows:
        # 분할이 갈리지 않는 데이터셋(DiDeMo)의 일반 행은 논문이 보고한 표준 분할로 둡니다.
        groups.setdefault(r.get("split_group") or "as reported", []).append(r)
    per_group = per_group or max(5, 15 // len(groups))
    ties = {g: sum(r[metric] == v[0][metric] for r in v) for g, v in groups.items()}
    if metric in RANK_METRICS:  # MdR은 1.0, 2.0에 몰려 공동 1위가 많습니다. 공동 1위는 자르지 않습니다.
        picked = [r for g, v in groups.items() for r in v[:max(per_group, ties[g])]]
    else:
        picked = [r for g in groups.values() for r in g[:per_group]]
    tied = lambda g: f", {ties[g]} rows tie at the best" if metric in RANK_METRICS and ties[g] > 1 else ""
    note = ("results are ranked within each test split (split_group); values from different splits or zero-shot are "
            "not directly comparable: " + ", ".join(f"{g} ({len(v)} rows, best {v[0][metric]:g}{tied(g)})" for g, v in groups.items()))
    return picked, [note]


class KnowledgeBase:
    def __init__(self):
        self.kb = json.loads((KB / "kb.json").read_text(encoding="utf-8"))
        self.graph = Graph().parse(KB / "graph.ttl")
        self.ranks = rank_metrics.load()  # MdR, MnR. 그래프에는 없고 물었을 때만 행에 붙입니다.
        self.by_node = {node(mid): m for mid, m in self.kb["methods"].items()}
        # 같은 이름이 여러 대상에 붙으면(CLIP은 CLIP 논문과, 한 논문이 CLIP으로 부른 CLIP-straight)
        # 그 이름으로 가장 많은 논문이 가리킨 대상을 쓰고, 같으면 코퍼스 논문의 방법을 씁니다.
        cited = {}
        for e in self.kb["edges"]:
            cited.setdefault((names.key(e["name_in_paper"]), e["to"]), set()).add(e["paper"])
        candidates = {}
        for mid, m in self.kb["methods"].items():
            for name in [m["label"]] + m["aliases"]:
                if names.key(name):
                    candidates.setdefault(names.key(name), set()).add(mid)
        self.alias = {k: max(sorted(mids), key=lambda mid: (len(cited.get((k, mid), ())), mid.startswith("paper:")))
                      for k, mids in candidates.items()}
        self.dataset_alias = {names.key(label): k for k, labels in self.kb["datasets"].items()
                              for label in labels}
        self.dataset_alias.update({k: k for k in self.kb["datasets"]})

    # ---------- 이름 맞추기 ----------
    def method(self, name):
        if not name or not names.key(name):
            return None
        k = names.key(name)
        if k in self.alias:
            return self.alias[k]
        close = near.closest(k, self.alias)
        return self.alias[close] if close else None

    def reported_by(self, mid, notes: list = None):
        """이름만 같은 대상이 둘이고 mid가 결과를 낸 논문이 아니면, 같은 이름의 코퍼스 논문의 방법. 없으면 mid 그대로.
        CLIP이라는 이름은 인용이 많은 OpenAI의 CLIP으로 이어지는데, 결과와 위키는 2102.12443의 CLIP에만 있습니다."""
        if not SAME_NAME or not mid or self.kb["methods"][mid]["paper"]:
            return mid
        k = names.key(self.kb["methods"][mid]["label"])
        same = [i for i, m in self.kb["methods"].items() if m["paper"] and names.key(m["label"]) == k]
        if len(same) != 1:
            return mid
        paper = self.kb["methods"][same[0]]["paper"]
        if notes is not None:
            notes.append(f'"{self.kb["methods"][mid]["label"]}" here is the method of paper {paper} '
                         f'({self.kb["papers"][paper]["title"]}), not the cited work of the same name; '
                         f'say in the answer that it is the one of paper {paper}')
        return same[0]

    def dataset(self, name):
        if not name or not names.key(name):
            return None
        k = names.key(name)
        if k in self.dataset_alias:
            return self.dataset_alias[k]
        prefix = [d for d in self.kb["datasets"] if k.startswith(d) or d.startswith(k)]
        return min(prefix, key=len) if prefix else None

    def label(self, mid):
        m = self.kb["methods"][mid]
        return f'{m["label"]} ({m["paper"]})' if m["paper"] else m["label"]

    # ---------- 그래프 질의 ----------
    def results(self, method=None, dataset=None, direction=None, ranks=False):
        query = """PREFIX kb: <%s>
        SELECT ?m ?d ?split ?setting ?dir ?ev ?r1 ?r5 ?r10 ?warn ?name WHERE {
          ?r a kb:Result ; kb:ofMethod ?m ; kb:onDataset ?d ; kb:split ?split ; kb:setting ?setting ;
             kb:direction ?dir ; kb:evidence ?ev .
          OPTIONAL { ?r kb:Rat1 ?r1 } OPTIONAL { ?r kb:Rat5 ?r5 } OPTIONAL { ?r kb:Rat10 ?r10 }
          OPTIONAL { ?r kb:warning ?warn } OPTIONAL { ?r kb:datasetName ?name }
        }""" % KBN
        bindings = {}
        if method:
            bindings["m"] = node(method)
        if dataset:
            bindings["d"] = dataset_node(dataset)
        if direction:
            bindings["dir"] = Literal(direction)
        rows = []
        for row in self.graph.query(query, initBindings=bindings):
            mid = self.by_node[row.m]["id"]
            values = {m: (float(v) if v is not None else None) for m, v in zip(METRICS, (row.r1, row.r5, row.r10))}
            r = {"method": self.label(mid), "paper": self.kb["methods"][mid]["paper"],
                 "dataset": str(row.d).rsplit("_", 1)[-1], "split": str(row.split),
                 "setting": str(row.setting), "direction": str(row.dir), **values, "evidence": str(row.ev),
                 **({"warning": str(row.warn)} if row.warn is not None else {})}
            if ranks:  # R@10 뒤, 근거 앞에. 값이 없으면 키를 넣지 않습니다.
                more = {m: v for m, v in self.ranks.get(rank_metrics.key_of(r), {}).items() if v is not None}
                head = list(r).index("evidence")
                r = dict([*list(r.items())[:head], *more.items(), *list(r.items())[head:]])
            group = split_group(r["dataset"], r["split"], str(row.name or ""), r["setting"])
            if group:
                r["split_group"] = group
            rows.append(r)
        return rows

    def edges(self, method, relation):
        """(들어오는 관계, 나가는 관계). 근거는 kb.json에서 붙입니다."""
        predicate = {"builds_on": KBN.buildsOn, "compared_with": KBN.comparedWith}[relation]
        incoming = [self.by_node[s]["id"] for s in self.graph.subjects(predicate, node(method))]
        outgoing = [self.by_node[o]["id"] for o in self.graph.objects(node(method), predicate)]

        def found(a, b):
            return [e for e in self.kb["edges"] if e["from"] == a and e["to"] == b and e["relation"] == relation]

        def row(a, b, shown):
            es = found(a, b)
            r = {"method": shown, "evidence": [f'{e["paper"]} {e["evidence"]} (written as {e["name_in_paper"]})'
                                               for e in es]}
            # 근거가 모두 인용 없는 행이면 경고를 붙입니다(논문 자신의 변형일 수 있음).
            if es and all(e.get("warning") for e in es):
                r["warning"] = es[0]["warning"]
            return r
        return ([{**row(a, method, self.label(a)), "paper": self.kb["methods"][a]["paper"]} for a in incoming],
                [row(method, b, self.label(b)) for b in outgoing])


# 질의 고르기에 덧붙이는 읽는 법(5단계의 프롬프트 기준선). dev 질문의 오류에서 왔습니다(docs/RESULTS.md 5단계).
READING_RULES = """- The search direction is decided by what the search starts from. text-to-video: a text (sentence, caption, description) \
is the query and videos are retrieved. video-to-text: a video (clip, footage, scene, screen) is the query and texts are \
retrieved. Find which side is given and which side is searched for. Use text-to-video only if the question says nothing about it.
- R@K is how often the correct item is within the top K results. Correct at the very first result means R@1, within the \
top five means R@5, within the top ten means R@10. Words such as "best" or "first place among methods" rank the methods \
and do not set K.
- results asks the value of a named method, even if the value is a first-rank accuracy. higher_than asks which methods \
exceed one named method. best asks which method is highest when no method is named.
- papers_using_method_as_baseline: other papers put X in their comparison tables. baselines_of_method: X's own paper is \
the one comparing, and the question asks what it compared with."""
NAMES_AS_WRITTEN = "- Copy method and dataset names exactly as written in the question, without Korean particles."
NAMES_IN_ENGLISH = ("- A method or dataset name written in Korean letters is a transliteration of an English name (the spelling "
                    "can vary). Give the original English name, for example 엑스클립 is X-CLIP.")
AS_ASKED = "the method name and dataset as written in the question (null if none)"


def reading_guide(method_names: list = None, english_names: bool = True) -> str:
    """plan_prompt의 guide로 넘기는 글. method_names를 주면 방법 이름 목록을 함께 적습니다."""
    text = f"# How to read the question\n{READING_RULES}\n{NAMES_IN_ENGLISH if english_names else NAMES_AS_WRITTEN}"
    if method_names:
        text += f"\n\n# Method names in the knowledge base\n{', '.join(method_names)}"
    return text


def plan_prompt(kb: KnowledgeBase, question: str, tools: dict = None, feedback: str = "", memory: str = "",
                guide: str = "") -> tuple:
    """질의 고르기에 보내는 (system, user, 출력 schema). finetuning 데이터도 이 함수로 만들어 프롬프트가 같게 합니다.
    tools: 고를 수 있는 질의(기본은 TOOLS 전부). feedback: 앞선 질의에서 코드가 찾은 문제(다시 고르게 할 때만).
    memory: 피드백 메모리가 꺼낸 교훈(4단계). guide: reading_guide의 글(5단계). 모두 기본값이면 프롬프트는 예전과 같습니다."""
    tools = tools or TOOLS
    schema = {"type": "object", "properties": {
        "tool": {"type": "string", "enum": list(tools)},
        "method": {"type": ["string", "null"]},
        "other_method": {"type": ["string", "null"]},
        "dataset": {"type": ["string", "null"]},
        "metric": {"type": "string", "enum": list(METRICS)},
        "direction": {"type": "string", "enum": ["text-to-video", "video-to-text"]}},
        "required": ["tool", "method", "other_method", "dataset", "metric", "direction"]}
    listing = "\n".join(f"- {name}: {text}" for name, text in tools.items())
    datasets = ", ".join(labels[0] for labels in kb.kb["datasets"].values())
    user = (f"# Tools\n{listing}\n\n# Datasets in the knowledge base\n{datasets}\n\n# Question\n{question}\n\n"
            "Give the tool, the method name and dataset as written in the question (null if none), "
            "a second method name only if the question compares two named methods (other_method, otherwise null), "
            "the metric (R@1 if not stated) and the retrieval direction (text-to-video if not stated).")
    if guide:
        user = user.replace("# Question\n", f"{guide}\n\n# Question\n", 1)
        if NAMES_IN_ENGLISH in guide:  # 영어 이름을 내라는 설명과 "적힌 그대로"가 어긋나지 않게
            user = user.replace(AS_ASKED, "the method name and dataset (null if none)")
    if memory:
        user += f"\n\n# Lessons from earlier mistakes on similar questions\n{memory}\nApply a lesson only if it fits the question above."
    if feedback:
        user += f"\n\n# Problems found in your previous query\n{feedback}\nChoose the query again so that these are fixed."
    return PLAN_SYSTEM, user, schema


def plan(kb: KnowledgeBase, question: str, tools: dict = None, feedback: str = "", memory: str = "",
         guide: str = "") -> dict:
    """질문에 맞는 질의를 모델이 고릅니다. 인자는 plan_prompt와 같습니다."""
    system, user, schema = plan_prompt(kb, question, tools, feedback, memory, guide)
    return json.loads(llm.chat(system, user, schema=schema, num_predict=256)["text"])


def one_per_paper(rows: list) -> tuple:
    """같은 논문, 같은 분할 묶음의 행이 여럿이면 먼저 나온(가장 높은) 행만 둡니다. (남긴 행, 뺀 행 수).
    VindLU의 설정 네 개가 15행 상한의 자리를 차지해 다른 논문이 밀리던 것을 막습니다."""
    kept, seen = [], set()
    for r in rows:
        key = (r["paper"], r.get("split_group"))
        if key not in seen:
            seen.add(key)
            kept.append(r)
    return kept, len(rows) - len(kept)


SAME_NAME = True  # False면 고치기 전처럼 이름이 이어진 대상만 봅니다(비교 실험용)
OWN_TOOLS = ("results", "higher_than", "describe", "baselines_of_method", "bases_of_method")  # 그 방법의 논문이 있어야 답하는 질의
FULL_LISTS = True  # False면 고치기 전의 조회: 기준 행을 모두 주고 15행에서 자름(비교 실험용)


def best_references(rows: list, metric: str, notes: list) -> list:
    """기준 행(물은 방법 자신의 결과)은 분할 묶음마다 가장 좋은 행 하나만 둡니다.
    Querybank Normalisation의 설정 15개가 상한을 다 채워, 더 높은 방법이 한 행도 남지 않던 것을 막습니다."""
    best = {}
    for r in rows:
        if r.get("role") == REFERENCE_ROLE:
            g = r.get("split_group")
            if g not in best or score(r, metric) > score(best[g], metric):
                best[g] = r
    keep = {id(r) for r in best.values()}
    kept = [r for r in rows if r.get("role") != REFERENCE_ROLE or id(r) in keep]
    if len(kept) < len(rows):
        notes.append(f"{len(rows) - len(kept)} more reference rows are other settings of the asked method; only its best "
                     "row on each split is shown")
    return kept


def higher_than(rows: list, own: list, metric: str, notes: list) -> list:
    """질문의 방법(own 논문의 행)보다 높은 행. 같은 분할 묶음끼리만 비교합니다.
    - 기준 행에 표시를 하고 메모에 기준값을 적습니다(답에 기준값을 붙이는 데 씀).
    - 분할을 알 수 없는 행은 기준값 중 가장 높은 것과 비교해 '분할 미상'으로 표시합니다.
    - 기준 행이 없는 다른 분할의 행은 비교할 수 없어 빼고 수만 알립니다."""
    better = lambda value: score({metric: value}, metric)
    mine = [r for r in rows if r["paper"] in own]
    if not mine:
        # 기준값이 없으면 어느 방법이 더 높은지 알 수 없습니다. 상위 행을 주면 답이 그것을 '더 높다'고 나열했습니다.
        notes.append("the knowledge base has no result of that method on that dataset, so it cannot tell "
                     "which methods are higher")
        return []
    bars = {}
    for r in mine:
        g = r.get("split_group")
        bars[g] = max(bars.get(g, r[metric]), r[metric], key=better)
        r["role"] = "the asked method (reference)"
    top = max(bars.values(), key=better)
    higher_word = "better (lower)" if metric in RANK_METRICS else "higher"
    higher, skipped = [], 0
    for r in rows:
        if r["paper"] in own:
            continue
        g = r.get("split_group")
        if g in bars and g not in (None, NOT_STATED):
            if better(r[metric]) > better(bars[g]):
                higher.append({**r, "role": f"{higher_word} than the reference value {bars[g]:g} on the same split ({g})"})
        elif g in (None, NOT_STATED) or set(bars) <= {None, NOT_STATED}:
            # 분할을 모르는 행이거나 기준 행의 분할을 모르면, 가장 높은 기준값과 비교하고 분할이 다를 수 있다고 적습니다.
            if better(r[metric]) > better(top):
                higher.append({**r, "role": f"{higher_word} than the reference value {top:g}, but the split may differ"})
        else:
            skipped += 1
    higher, dropped = one_per_paper(higher)
    ref = max(mine, key=lambda r: score(r, metric))
    where = ", ".join(f'{k} "{ref[k]}"' for k in ("split", "setting") if ref.get(k))
    notes.append(f'reference value: {ref["method"]} {metric} {ref[metric]:g}' + (f" ({where})" if where else ""))
    if dropped:
        notes.append(f"{dropped} more rows are other settings of papers already listed on the same split; only the "
                     f"{'best' if metric in RANK_METRICS else 'highest'} row of each paper is shown")
    if skipped:
        notes.append(f"{skipped} rows on other test splits are not compared because the asked method has no result "
                     f"on those splits")
    return mine + higher


REFERENCE_ROLE = "the asked method (reference)"


PAPER_SUFFIX = re.compile(r"\s*\(\d{4}\.\d{4,5}\)\s*$")


def is_candidate(row: dict, among: set) -> bool:
    """행의 방법이 후보인가. among이 '이름 (논문 id)' 그대로면 그 키로, 이름만 주면 이름 키로 맞춥니다."""
    return names.key(row["method"]) in among or names.key(PAPER_SUFFIX.sub("", row["method"])) in among


def candidate_keys(p: dict, notes: list):
    """plan의 among(앞 조회가 찾은 방법 이름 목록)을 이름 키 집합으로. among이 없으면 None(후보를 좁히지 않음)."""
    if p.get("among") is None:
        return None
    keys = {names.key(x) for x in p["among"] if names.key(x)}
    notes.append(f"only the {len(keys)} methods found by the earlier lookup are considered" if keys else
                 "the earlier lookup found no methods, so there are no candidates")
    return keys


PAIR_ROWS = True  # False면 두 방법의 행을 앞에서 15개만 줌(비교 조건)


def pair_rows(rows: list, metric: str, limit: int = 15) -> list:
    """두 방법의 행이 상한보다 많으면 분할마다 각 방법의 가장 좋은 행을 먼저 남깁니다.
    Querybank Normalisation처럼 행이 26개인 방법이 앞에 오면 다른 방법의 행이 모두 잘리던 것을 막습니다."""
    if len(rows) <= limit:
        return rows
    best = {}
    for n, r in enumerate(rows):
        k = (r["role"], r.get("split_group"))
        if k not in best or score(r, metric) > score(rows[best[k]], metric):
            best[k] = n
    keep = set(best.values())
    keep |= set([n for n in range(len(rows)) if n not in keep][:max(0, limit - len(keep))])
    return [r for n, r in enumerate(rows) if n in keep]


def run(kb: KnowledgeBase, p: dict) -> tuple:
    """(질의 결과, 위키를 읽을 논문 목록, 메모)."""
    mid, dataset = kb.method(p["method"]), kb.dataset(p["dataset"])
    notes = []
    if p["method"] and not mid:
        notes.append(f'method "{p["method"]}" is not in the knowledge base')
    if p["dataset"] and not dataset:
        notes.append(f'dataset "{p["dataset"]}" is not in the knowledge base')
    if p["tool"] in OWN_TOOLS:
        mid = kb.reported_by(mid, notes)
    tool, metric, direction = p["tool"], p["metric"], p["direction"]
    own = [kb.kb["methods"][mid]["paper"]] if mid and kb.kb["methods"][mid]["paper"] else []
    other = kb.method(p.get("other_method"))
    if p.get("other_method") and not other:
        notes.append(f'method "{p["other_method"]}" is not in the knowledge base')
    if tool in OWN_TOOLS and tool not in RELATIONS:
        other = kb.reported_by(other, notes)
    if other and other == mid:
        other = None
    ranked = metric in RANK_METRICS
    ranks = ranked or bool(p.get("ranks"))  # ranks: R@K로 순위를 매기되 MdR, MnR도 함께 물은 질문
    if ranked and tool not in RELATIONS and tool != "describe":
        notes.append(f"{metric} is the rank of the correct item, so a lower value is better"
                     + ("; rows are listed from the best (lowest) value" if tool in ("best", "higher_than") else ""))
    if other and tool not in RELATIONS:
        # 두 방법을 비교하는 질문: 두 방법의 결과를 함께 줍니다(한쪽만 주면 답이 다른 쪽은 없다고 했습니다).
        rows = []
        for who, m in (("the first asked method", mid), ("the second asked method", other)):
            if not m:
                continue
            mine = [{**r, "role": who} for r in kb.results(m, dataset, direction, ranks) if r.get(metric) is not None]
            if not mine:
                notes.append(f'the knowledge base has no {direction} {metric} result of {kb.label(m)}'
                             + (" on that dataset" if dataset else ""))
            rows += mine
        notes.append("two methods were asked: compare their rows only where the test split (split_group) is the "
                     "same; values from different splits or zero-shot are not directly comparable")
        own += [kb.kb["methods"][other]["paper"]] if kb.kb["methods"][other]["paper"] else []
        papers = list(dict.fromkeys(own + [r["paper"] for r in rows if r.get("paper")]))[:3]
        return (pair_rows(rows, metric) if PAIR_ROWS else rows[:15]), papers, notes
    if tool == "results":
        rows = kb.results(mid, dataset, ranks=ranks) if (mid or dataset) else []
        if ranked:  # 다른 지표만 있는 행을 물은 지표의 답으로 쓰지 않게, 값이 있는 행만 줍니다.
            rows = [r for r in rows if r.get(metric) is not None]
            if not rows:
                notes.append(f"the knowledge base has no {metric} result for this question")
    elif tool in ("higher_than", "best"):
        every = kb.results(None, dataset, direction, ranks) if dataset else []
        rows = sorted([r for r in every if r.get(metric) is not None], key=lambda r: -score(r, metric))
        if ranked and every:
            notes.append(coverage_note(metric, direction, len({r["paper"] for r in rows}), len({r["paper"] for r in every})))
        among = candidate_keys(p, notes)  # 3-4: 앞 조회가 찾은 방법으로 후보를 좁힘(없으면 None이고 동작은 그대로)
        limit = 15
        if tool == "best":
            if among is not None:
                rows, dropped = one_per_paper([r for r in rows if is_candidate(r, among)])
                if dropped:
                    notes.append(f"{dropped} more rows are other settings of papers already listed; only the "
                                 f"{'best' if ranked else 'highest'} row of each paper is shown")
                if FULL_LISTS:  # 앞 조회가 고른 후보는 모두 답이 될 수 있어 분할마다 자르지 않습니다
                    limit = MAX_ROWS
            rows, more = rank_by_split(rows, metric, per_group=None if limit == 15 else limit)
            notes += more
        elif tool == "higher_than" and mid:
            rows = higher_than(rows, own, metric, notes)
            if among is not None:  # 기준 행은 남기고, 나머지는 후보인 방법만
                rows = [r for r in rows if r.get("role") == REFERENCE_ROLE or is_candidate(r, among)]
            if FULL_LISTS:
                rows, limit = best_references(rows, metric, notes), MAX_ROWS
            if len(rows) > limit:
                notes.append(f"only the first {limit} of {len(rows)} rows (reference rows and the {'best' if ranked else 'highest'} results) are shown")
        rows = rows[:limit]
    elif tool in RELATIONS and mid:
        relation, incoming_side = RELATIONS[tool]
        incoming, outgoing = kb.edges(mid, relation)
        verb = relation.replace("_", " ")
        if incoming_side:  # 다른 방법 -> 주어진 방법
            rows = [{"relation": f"{m['method']} {verb} {kb.label(mid)}", **m} for m in incoming]
        else:  # 주어진 방법 -> 다른 방법
            rows = [{"relation": f"{kb.label(mid)} {verb} {m['method']}", **m} for m in outgoing]
        # 인용 없는 비교 행(논문 자신의 ablation 변형일 수 있음)은 목록에서 빼고 이름만 알립니다.
        uncited = [r for r in rows if r.get("warning")]
        if uncited:
            rows = [r for r in rows if not r.get("warning")]
            notes.append(f"{len(uncited)} rows without a citation are not listed because they may be the paper's own "
                         f"variants (ablation rows): {', '.join(r['method'] for r in uncited)}")
        # 다른 방향의 행은 주지 않고, 이 방향이 비었을 때 그 수만 알립니다(답이 두 방향을 섞지 않게).
        other = outgoing if incoming_side else incoming
        if not rows and other:
            notes.append(f"no relation in the asked direction; {len(other)} relations exist in the opposite "
                         f"direction ({'the given method ' + verb + ' others' if incoming_side else 'others ' + verb + ' the given method'})")
    else:
        rows = []
    papers = list(dict.fromkeys(own + [r["paper"] for r in rows if r.get("paper")]))[:3]
    return rows, papers, notes


def restore_latex(text: str) -> str:
    """모델이 JSON 문자열에 \\text, \\frac을 이스케이프 없이 쓰면 \\t, \\f가 탭과 폼피드로 읽힙니다.
    답에 탭, 백스페이스, 폼피드, CR이 올 일은 없어 역슬래시와 글자로 되돌립니다.
    줄바꿈은 진짜 줄바꿈일 수 있어 $...$ 수식 안에서 글자가 이어질 때만(\\nabla, \\neq) 되돌립니다."""
    text = text.translate({ord("\t"): "\\t", ord("\b"): "\\b", ord("\f"): "\\f", ord("\r"): "\\r"})
    # 답 끝에 JSON의 닫는 괄호가 딸려 들어온 경우(... [W1] }). 괄호 짝이 맞지 않을 때만 뗍니다.
    if text.rstrip().endswith("}") and text.count("}") > text.count("{"):
        text = text.rstrip()[:-1].rstrip()
    return re.sub(r"\$[^$]{1,300}?\$", lambda m: re.sub(r"\n(?=[a-z])", r"\\n", m.group())
                  if "\n\n" not in m.group() else m.group(), text)


def source_of(row: dict) -> str:
    """행의 근거 한 줄. 관계 행은 근거가 여럿일 수 있습니다."""
    evidence = row.get("evidence")
    if isinstance(evidence, list):
        evidence = "; ".join(evidence)
    label = row.get("relation") or " ".join(
        str(x) for x in (row.get("method"), row.get("dataset"), row.get("split"), row.get("setting")) if x)
    line = f"{label}: {evidence}" if evidence else label
    return f'{line} (warning: {row["warning"]})' if row.get("warning") else line


def cited_ids(answer: str) -> list:
    """[3], [3, 5], [W1]에서 id를 순서대로, 한 번씩."""
    found = []
    for group in re.findall(r"\[((?:W?\d+\s*,\s*)*W?\d+)\]", answer):
        found += [x.strip() for x in group.split(",")]
    return list(dict.fromkeys(found))


# \w는 한글도 포함해 "44.5입니다"의 수치를 놓칩니다(영어 답만 가정했던 정규식). 영문자, 숫자, 점만 경계로 봅니다.
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d{1,3}\.\d+(?![A-Za-z0-9_.])")


def numbers_in(text: str) -> set:
    """소수 값. arXiv id(2104.08860)는 뺍니다."""
    return {float(x) for x in NUMBER.findall(re.sub(r"\d{4}\.\d{4,5}", " ", text))}


# False면 고치기 전의 점검: 번호 뒤에서 문장을 끊고, 딸린 줄에도 번호를 요구하고, 설정 이름을 방법 이름으로 봅니다(비교 실험용)
FAIR_CHECKS = True
BULLET = re.compile(r"\s*([*\-•]|\d+\.)\s")
IDS = r"\[(?:W?\d+\s*,\s*)*W?\d+\]"
ID_GROUP = re.compile(rf"{IDS}(?:\s*{IDS})*")
# 번호 바로 뒤에 그 번호의 값이 오는 꼴: 'VLAB [1] R@1: 57.5', 'VLAB [1] (57.5%)', 'VLAB [1] 이 57.5'
VALUE_AFTER_ID = re.compile(rf"{IDS}\s*[:(]?\s*(?:[은는이가의]\s*)?(?:R@\d+|MdR|MnR)?\s*(?:점수|값)?\s*[은는이가:=]?\s*\d+\.\d")
ITEM_END = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z(가-힣])")
NOTE_LINE = re.compile(r"\s*([*\-•]|\d+\.)\s+\W*(?:참고|주의|비고|note)\b\W*", re.I)
# 방법이나 설정을 가리키는 낱말: 숫자나 중간 대문자가 있는 것(CLIP4Clip, 1k-A, 7k-Train)
NAMED_WORD = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9\-/]*[A-Za-z])(?:[A-Za-z0-9][A-Za-z0-9\-/]*[A-Z0-9][A-Za-z0-9\-/]*|\d[A-Za-z0-9\-/]*)(?![A-Za-z0-9])")
SETTING_WORDS = {"설정", "분할", "결과", "기준", "백본", "방향", "사용", "setting", "settings", "split", "backbone", "result", "results"}
CLAIMS = re.compile(r"\bvs\b|보다|대비|높|낮|좋|나은|낫|앞서|앞선|뒤지|우수|최고|가장|\d\s*위", re.I)  # 순위나 비교를 말하는 줄
COMPARES = re.compile(r"\bvs\b|보다|대비|반면|차이", re.I)


def value_after_id(sentence: str) -> bool:
    """값을 번호 뒤에 쓴 문장인가. 첫 번호 앞에 수치가 있으면 값을 번호 앞에 쓴 것으로 봅니다."""
    first = ID_GROUP.search(sentence)
    return bool(first and VALUE_AFTER_ID.match(sentence, first.start()) and not numbers_in(sentence[:first.start()]))


def sentences(line: str) -> list:
    """서술 줄을 문장으로. 값을 번호 뒤에 쓴 문장은 번호 뒤에서 끊지 않습니다."""
    if not FAIR_CHECKS:
        return ITEM_END.split(line)
    out = []
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(가-힣])", line):
        out += [s] if value_after_id(s) else ITEM_END.split(s)
    return out


def id_parts(sentence: str) -> list:
    """값을 번호 뒤에 쓴 문장을 번호마다 나눕니다. 다음 번호가 나오기 전의 마지막 수치까지가 앞 번호의 것입니다.
    'A [2] R@1: 40.4, B [3] R@1: 30.7' -> 'A [2] R@1: 40.4', ', B [3] R@1: 30.7'"""
    if not (FAIR_CHECKS and not BULLET.match(sentence) and value_after_id(sentence)):
        return [sentence]
    masked = re.sub(r"\d{4}\.\d{4,5}", lambda m: "x" * len(m.group()), sentence)  # arXiv id는 수치가 아님
    groups, cuts = list(ID_GROUP.finditer(masked)), [0]
    for a, b in zip(groups, groups[1:]):
        inside = [m.end() for m in NUMBER.finditer(masked, a.end(), b.start())]
        if inside:
            cuts.append(inside[-1])
    return [sentence[i:j] for i, j in zip(cuts, cuts[1:] + [len(sentence)])]


def answer_items(body: str) -> list:
    """목록 줄은 줄 하나, 서술은 문장 하나가 항목입니다."""
    items = []
    for line in [l.strip() for l in body.split("\n") if l.strip()]:
        items += [line] if BULLET.match(line) else sentences(line)
    return items


def follower_lines(body: str, rows: list) -> dict:
    """근거 번호가 없어도 되는 목록 줄: {줄 번호: 근거를 주는 줄 번호}.
    - 딸린 설명: 번호가 있는 항목 바로 아래의 더 들여 쓴 줄이나 '참고:', '주의:' 줄. 수치와 순위 이야기가 없고,
      방법과 설정의 이름은 근거를 주는 행이나 물은 방법의 행에 있는 것만
    - 제목: 수치 없이 콜론으로 끝나고 바로 아래에 더 들여 쓴 항목이 있는 줄"""
    if not FAIR_CHECKS:
        return {}
    lines = body.split("\n")
    bullets = [(n, len(l) - len(l.lstrip()), l) for n, l in enumerate(lines) if BULLET.match(l)]
    found, parent = {}, None
    refs = [r for r in rows if r.get("role") == REFERENCE_ROLE]

    def known(line: str, sources: list) -> bool:
        have = names.key(json.dumps(sources, ensure_ascii=False))
        return all(names.key(w) in have for w in NAMED_WORD.findall(line))

    for k, (n, indent, line) in enumerate(bullets):
        if cited_ids(line):
            ids = [int(i) for i in cited_ids(line) if i.isdigit() and 1 <= int(i) <= len(rows)]
            parent = (n, indent, [rows[i - 1] for i in ids] + refs)
            continue
        below = bullets[k + 1] if k + 1 < len(bullets) else None
        if numbers_in(line) or CLAIMS.search(line):
            continue
        if re.search(r":\W*$", line) and below and below[1] > indent and known(line, rows):
            found[n] = below[0]
        elif parent and (indent > parent[1] or NOTE_LINE.match(line)) and known(line, parent[2]):
            found[n] = parent[0]
    return found


def item_name(item: str) -> str:
    """목록 항목 앞의 방법 이름(굵게 쓴 이름, 또는 콜론이나 괄호 앞). 방법 이름처럼 생긴 것만 돌려줍니다:
    3단어 이하이고 첫 글자 뒤에 대문자나 숫자가 있는 것(CLIP4Clip, X-Pool, TS2-Net).
    'Input data augmentation' 같은 설명 제목이나 'CLIP4Clip with ViT-B/32' 같은 서술을 이름으로 보던 오판을 막습니다."""
    bold = re.search(r"\*\*(.+?)\*\*", item)
    head = bold.group(1) if bold else re.split(r"[:(\[]", re.sub(r"^([*\-•]|\d+\.)\s+", "", item))[0]
    head = re.split(r"\s(?:with|using|on|and|for|in|via|achieves|reports)\s", head.strip())[0].strip(" .,;")
    # 단어 하나 안에 중간 대문자나 숫자가 있어야 합니다(CLIP4Clip, MMT). 'Ensemble of Video'는 이름이 아닙니다.
    if len(head.split()) > 3 or not any(re.search(r"[A-Z0-9]", w[1:]) for w in head.split()):
        return ""
    return head


def names_setting(name: str, material: list) -> bool:
    """방법이 아니라 인용한 행의 설정, 분할, 방향을 적은 이름인가('ViT-B/32, Text-to-Video', 'GT Proposals 설정').
    낱말이 모두 인용한 행 하나에 있어야 합니다. 4자 이상이면 줄인 말도 봅니다(Proposals와 prop.)."""
    words = [k for w in re.split(r"[\s,()]+", name) if w.lower() not in SETTING_WORDS and (k := names.key(w))]
    for text in material if FAIR_CHECKS and words else []:
        if not text.startswith("{"):
            continue  # 위키 페이지에는 다른 방법의 이름도 많아 행만 봅니다
        have = {names.key(w) for w in re.split(r'[\s,()":]+', text)} - {""}
        if all(any(w == h or min(len(w), len(h)) >= 4 and (w.startswith(h) or h.startswith(w)) for h in have) for w in words):
            return True
    return False


def pair_numbers(p: dict, rows: list) -> dict:
    """두 방법을 비교하는 질의면 {방법 이름의 키: 그 방법의 물은 지표 값}. 아니면 빈 것."""
    if not (FAIR_CHECKS and p.get("tool") == "results" and p.get("method") and p.get("other_method")):
        return {}
    found = {}
    for r in rows:
        if r.get(p["metric"]) is not None:
            found.setdefault(names.key(PAPER_SUFFIX.sub("", r["method"])), set()).add(float(r[p["metric"]]))
    return found


def unsupported(answer: str, texts: dict, pair: dict = None) -> list:
    """답의 항목마다, 붙은 id의 자료에 항목의 수치와(목록 항목이면) 방법 이름이 있는지 봅니다.
    texts: id -> 그 id로 준 자료의 글(행이면 행 전체, 위키면 페이지, 발췌문이면 발췌문).
    없는 것을 [{'item', 'cited', 'numbers', 'name'}]로 돌려줍니다. 수치는 소수만 봅니다.
    pair(pair_numbers)가 있으면, 인용한 행의 수치를 바르게 쓴 비교 문장에 상대 방법의 값이 있어도 됩니다."""
    found = []
    for item in [x for i in answer_items(answer.split("\n\nSources\n")[0]) for x in id_parts(i)]:
        ids = [i for i in cited_ids(item) if i in texts]
        if not ids:
            continue
        material = " ".join(texts[i] for i in ids)
        have = numbers_in(material)
        said = numbers_in(re.sub(r"\[[^\]]*\]", " ", item))
        missing = sorted(n for n in said if n not in have)
        if missing and pair and said & have:
            key = names.key(item)
            other = {n for m, values in pair.items() if COMPARES.search(item) or m in key for n in values}
            missing = [n for n in missing if n not in other]
        name = item_name(item) if re.match(r"\s*([*\-•]|\d+\.)\s", item) else ""
        name_missing = bool(names.key(name)) and len(names.key(name)) >= 3 and names.key(name) not in names.key(material) \
            and not names_setting(name, [texts[i] for i in ids])
        if missing or name_missing:
            found.append({"item": item[:200], "cited": ids, "numbers": missing, "name": name if name_missing else ""})
    return found


def attach_sources(answer: str, rows: list, pages: dict) -> tuple:
    """(근거를 붙인 답, 인용 점검). 근거는 모델이 쓰지 않고 코드가 행과 페이지에서 가져옵니다."""
    sources, unknown = {}, []
    for i in cited_ids(answer):
        if i.startswith("W") and i in pages:
            sources[i] = f"wiki page of {pages[i]}"
        elif i.isdigit() and 1 <= int(i) <= len(rows):
            sources[i] = source_of(rows[int(i) - 1])
        else:
            unknown.append(i)
    # 목록 항목인데 id가 없는 줄의 수. 근거가 빠진 것을 숫자로 봅니다.
    lines, free = answer.split("\n"), follower_lines(answer, rows)
    items = [l for l in lines if re.match(r"\s*([*\-]|\d+\.)\s", l)]
    uncited = sum(not cited_ids(l) for n, l in enumerate(lines) if n not in free and re.match(r"\s*([*\-]|\d+\.)\s", l))
    check = {"cited": len(sources), "unknown_ids": unknown, "list_items": len(items), "uncited_items": uncited,
             "rows_given": len(rows), "pages_given": len(pages), "sources": dict(sources)}
    if sources:
        answer += "\n\nSources\n" + "\n".join(f"[{i}] {s}" for i, s in sources.items())
    return answer, check


def with_reference(answer: str, rows: list, metric: str) -> str:
    """'더 높다' 답에 비교 기준값을 코드가 붙입니다(모델에게 쓰라고 하면 9B 모델이 빠뜨렸습니다).
    무엇보다 높은지, 분할과 설정이 무엇인지를 답만 보고 확인할 수 있게 합니다."""
    refs = [r for r in rows if r.get("role") == "the asked method (reference)" and r.get(metric) is not None]
    if not refs:
        return answer
    lines = [f"- {source_of(r)}: {metric} {r[metric]:g}" for r in refs]
    block = ("Reference values of the asked method (added by code; each method is compared with the reference on "
             "the same test split where the split is known):\n" + "\n".join(lines))
    body, sep, sources = answer.partition("\n\nSources\n")
    return f"{body}\n\n{block}{sep}{sources}"


WIKI_CHARS = 12000  # 답에 주는 위키 페이지당 글자 수


def ask(kb: KnowledgeBase, question: str) -> dict:
    p = plan(kb, question)
    rows, papers, notes = run(kb, p)
    wiki = {a: page_body((WIKI / "papers" / f"{a}.md").read_text(encoding="utf-8"))[:WIKI_CHARS]
            for a in papers if (WIKI / "papers" / f"{a}.md").exists()}
    return answer_with(question, p, rows, papers, notes, wiki)


def answer_request(question: str, p: dict, rows: list, papers: list, notes: list, wiki: dict) -> dict:
    """답 쓰기에 줄 것: 모델에 보낼 요청(request), 준 행(given), 위키 id -> 논문(pages), 점검에 쓸 자료(material).
    notes에는 행이 많을 때의 안내를 덧붙입니다."""
    if len(rows) > MAX_ROWS:
        notes.append(f"only the first {MAX_ROWS} of {len(rows)} rows are shown")
    given = rows[:MAX_ROWS]
    pages = {f"W{n}": a for n, a in enumerate((a for a in papers if a in wiki), 1)}
    texts = [f"## [{w}] wiki page of {a}\n" + wiki[a] for w, a in pages.items()]
    context = ("# Knowledge base query\n" + json.dumps(
        {"query": p, "notes": notes, "rows": [{"id": n, **r} for n, r in enumerate(given, 1)]},
        ensure_ascii=False, indent=1) + "\n\n# Wiki pages\n" + ("\n\n---\n\n".join(texts) or "(none)"))
    material = {str(n): json.dumps(r, ensure_ascii=False) for n, r in enumerate(given, 1)}
    material.update({w: t for w, t in zip(pages, texts)})
    return {"request": f"{context}\n\n# Question\n{question}", "given": given, "pages": pages, "material": material}


def answer_with(question: str, p: dict, rows: list, papers: list, notes: list, wiki: dict) -> dict:
    """질의 결과(행, 논문, 메모)와 위키 본문(논문 id -> 글)으로 답을 씁니다. ask()의 뒷부분을 떼어 낸 것으로,
    질의 결과를 어디서 받든(직접 호출, MCP 도구) 같은 프롬프트가 만들어지게 합니다."""
    a = answer_request(question, p, rows, papers, notes, wiki)
    answer, check = compose(ANSWER_SYSTEM, a["request"], a["given"], a["pages"], a["material"])
    answer = with_reference(answer, rows, p["metric"])
    return {"answer": answer, "citations": check, "plan": p, "notes": notes, "rows": rows, "papers": papers}


def flag_unsupported(answer: str, check: dict, texts: dict, pair: dict = None) -> str:
    """근거 점검: 붙은 id의 자료에 없는 수치나 이름을 답에 표시하고 점검 기록에 남깁니다(다시 쓰게 하지는 않음)."""
    problems = unsupported(answer, texts, pair)
    check["unsupported"] = problems
    if not problems:
        return answer
    lines = [f'- {p["item"].strip()[:120]}: ' + ", ".join(
        ([f'numbers {", ".join(f"{n:g}" for n in p["numbers"])}'] if p["numbers"] else []) +
        ([f'name {p["name"]}'] if p["name"] else [])) + f' not in [{", ".join(p["cited"])}]' for p in problems]
    block = "Check (added by code): these items have numbers or names that are not in the cited material:\n" + "\n".join(lines)
    body, sep, sources = answer.partition("\n\nSources\n")
    return f"{body}\n\n{block}{sep}{sources}"


def compose(system: str, request: str, given: list, pages: dict, texts: dict = None, pair: dict = None) -> tuple:
    """답 쓰기, id 점검, 한 번의 다시 쓰기, 근거 점검. 사람 판정 시험의 RAG 조건도 같은 함수를 씁니다.
    texts: id -> 그 id로 준 자료의 글. 주면 답의 수치와 이름이 그 자료에 있는지 점검합니다."""
    answer, check = draft_and_retry(system, request, given, pages)
    if texts:
        answer = flag_unsupported(answer, check, texts, pair)
    return answer, check


def draft_and_retry(system: str, request: str, given: list, pages: dict) -> tuple:
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    draft = restore_latex(json.loads(llm.chat(system, request, schema=schema, num_predict=2048)["text"])["answer"])
    answer, check = attach_sources(draft, given, pages)
    # id가 하나도 없거나 id 없는 목록 항목이 있으면, 무엇이 빠졌는지 알려 주고 한 번만 다시 쓰게 합니다.
    material = given or pages
    if material and "do not know" not in draft.lower() and (check["cited"] == 0 or check["uncited_items"]):
        feedback = (f"{request}\n\n# Your previous answer\n{draft}\n\n# Check result\nSome facts in your answer have "
                    "no source id. Write the same answer again, adding the id of the row or page right after each "
                    "fact, in the form: A builds on B [1] and C [2].")
        check["retried"] = True
        try:
            again = restore_latex(json.loads(llm.chat(system, feedback, schema=schema,
                                                      num_predict=2048)["text"])["answer"])
            answer2, check2 = attach_sources(again, given, pages)
            if check2["cited"] > check["cited"] and check2["uncited_items"] <= check["uncited_items"]:
                answer, check = answer2, {**check2, "retried": True}
        except (RuntimeError, ValueError, KeyError) as error:  # 다시 쓰기가 실패하면 처음 답을 둡니다
            check["retry_error"] = str(error)[:100]
    return answer, check


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--file")
    args = parser.parse_args()
    kb = KnowledgeBase()
    if args.question:
        out = ask(kb, args.question)
        print(json.dumps({k: out[k] for k in ("plan", "notes", "papers", "citations")}, ensure_ascii=False))
        print(f'rows: {len(out["rows"])}')
        for r in out["rows"][:10]:
            print("  ", json.dumps(r, ensure_ascii=False)[:220])
        print("\n" + out["answer"])
        return
    questions = [q.strip() for q in open(args.file, encoding="utf-8") if q.strip()]
    log = RUNS / "kb_ask.jsonl"
    with log.open("w", encoding="utf-8", newline="\n") as f:
        for number, question in enumerate(questions, start=1):
            began = time.time()
            try:
                out = ask(kb, question)
            except (RuntimeError, ValueError, KeyError) as error:
                out = {"answer": None, "error": str(error)[:300]}
            row = {"id": f"q{number}", "question": question, **out, "seconds": round(time.time() - began, 1),
                   "total": len(questions)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f'{number}/{len(questions)} {row["seconds"]}s {question}\n  -> {str(row["answer"])[:300]}',
                  flush=True)


if __name__ == "__main__":
    main()

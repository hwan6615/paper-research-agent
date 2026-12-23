"""6단계 B의 새 판정 71개를 사람이 검수하는 화면을 만듭니다. 모델은 부르지 않습니다.

  python experiments/oa_review.py          eval/runs/oa_review.html을 씁니다(논문 원문이 들어 있어 커밋하지 않음)
  python experiments/oa_review.py report   검수 결과(eval/runs/oa_human.json)로 일치율과 6단계 표를 다시 계산합니다

Claude의 판정과 이유는 사람이 고른 뒤에만 보입니다. 처음 고른 판정(first)과 마지막 판정(verdict)을 따로 저장합니다.
갈린 항목을 이야기한 뒤 합의한 판정은 oa_human.json의 settled에 적습니다.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import names  # noqa: E402

RUNS = ROOT / "eval/runs"
CUES = re.compile(r"\b(bas(?:ed|is)|buil[dt]|extend|adopt|adapt|inspir|follow|leverag|utiliz|us(?:e|ing)|backbone|initializ|employ)", re.I)
MAX_TEXTS = 5


def blocks(text: str) -> list:
    """(시작 줄, 표의 줄들). 이어진 '|' 줄이 표 하나."""
    lines, out, start = text.splitlines(), [], None
    for i, line in enumerate(lines + [""]):
        if line.startswith("|"):
            start = i if start is None else start
        elif start is not None:
            out.append((start, lines[start:i]))
            start = None
    return out


def caption(lines: list, start: int, end: int) -> str:
    near = [x for x in lines[max(0, start - 4):start][::-1] + lines[end:end + 4] if re.match(r"\W*(Table|TABLE)\b", x)]
    return near[0][:400] if near else ""


def tables(text: str, keys: set, quote: str) -> list:
    out, lines = [], text.splitlines()
    for start, rows in blocks(text):
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        hits = []
        for i, (row, line) in enumerate(zip(cells, rows)):
            first = names.key(re.sub(r"\[[^\]]*\]", "", next((c for c in row if re.search(r"[A-Za-z]{2}", c)), "")))
            if quote in line or (re.search(r"\d", line) and any(first == k or (len(k) >= 4 and first.startswith(k)) for k in keys)):
                hits.append(i)
        if hits:
            keep = [i for i, r in enumerate(cells) if not all(re.fullmatch(r":?-*:?", c) for c in r)]
            out.append({"caption": caption(lines, start, start + len(rows)), "rows": [cells[i] for i in keep],
                        "hits": [keep.index(i) for i in hits if i in keep], "quoted": any(quote in r for r in rows)})
    out.sort(key=lambda t: not t["quoted"])  # 근거 줄이 든 표는 반드시 남깁니다
    return [{k: v for k, v in t.items() if k != "quoted"} for t in out[:3]]


def texts(text: str, spelled: list, quote: str, relation: str) -> tuple:
    """이름이 나오는 문장 조각을 원문 순서로. Claude가 근거로 쓴 자리는 반드시 넣되 따로 표시하지 않습니다."""
    find = re.compile("|".join(rf"(?<![\w-]){re.escape(n)}(?![\w-])" for n in sorted(spelled, key=len, reverse=True)), re.I)
    spots, at = [], 0
    for line in text.splitlines(keepends=True):
        if not line.startswith("|"):
            spots += [at + m.start() for m in find.finditer(line)]
        at += len(line)
    must = [] if quote.startswith("|") else [text.index(quote) + len(quote) // 2]
    around = lambda s: text[max(0, s - 150):s + 200]
    order = sorted(spots, key=lambda s: not (relation == "builds_on" and CUES.search(around(s))))
    chosen = []
    for s in must + order:
        if len(chosen) < MAX_TEXTS and all(abs(s - c) > 350 for c in chosen):
            chosen.append(s)
    out = []
    for s in sorted(chosen):
        a, b = max(0, s - 300), min(len(text), s + 350)
        a = text.find(" ", a) + 1 if a else 0
        b = text.rfind(" ", a, b) if b < len(text) else b
        out.append(text[a:b].strip())
    return out, len(spots)


def items() -> list:
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    kb = load(ROOT / "kb/kb.json")
    out = []
    pairs = list(zip(load(RUNS / "oa_pending.json"), load(RUNS / "oa_judgments.json")))
    for n, (p, j) in enumerate(pairs):
        assert (p["question_id"], p["item"]) == (j["question_id"], j["item"]) and p["paper"] == j["quote"]["paper"]
        text = (ROOT / f"raw/parsed/{p['paper']}.md").read_text(encoding="utf-8")
        paper = kb["papers"][p["paper"]]
        # 들어오는 질문(X와 비교한 논문은?)의 항목은 논문이므로, 대상 방법의 별칭은 대표 이름으로 찾습니다
        target = kb["methods"].get(p["item"]) or next((m for m in kb["methods"].values() if m["label"] == p["target_label"]), None)
        aliases = [a for a in (target["aliases"] if target else [])]
        spelled = list(dict.fromkeys(re.sub(r"\s*\[[^\]]*\]|\s*\([^()]*\)$", "", x).strip() for x in p["target_written_as"]))
        keys = {names.key(x) for x in spelled + aliases if len(names.key(x)) >= 2}
        shown, total = texts(text, spelled, j["quote"]["text"], p["relation"])
        out.append({"id": f"{p['question_id']}|{p['item']}", "qid": p["question_id"], "question": p["question"], "relation": p["relation"],
                    "paper": p["paper"], "title": paper["title"], "proposed": kb["methods"][paper["method"]]["label"],
                    "written": p["target_written_as"], "aliases": sorted(set(aliases) - set(p["target_written_as"])),
                    "reference": (target or {}).get("reference") or "", "tables": tables(text, keys, j["quote"]["text"]),
                    "texts": shown, "mentions": total, "find": spelled,
                    "claude": {"verdict": j["verdict"], "reason": j["reason"], "quote": j["quote"]["text"], "same": bool(j.get("same_as"))},
                    "order": n})
    out.sort(key=lambda x: (x["relation"] != "compared_with", x["qid"], x["order"]))  # 같은 질문끼리 모으고, 안에서는 섞인 순서 그대로
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>판정 71개 검수</title>
<style>
 :root { --ink:#1d2433; --soft:#5b6475; --line:#dde1e8; --bg:#f4f6f9; --blue:#1f5fbf; --green:#1c7a4a; --red:#b3322b; --amber:#9a5b00; }
 * { box-sizing:border-box } body { margin:0; font:15px/1.6 "Pretendard","Segoe UI","Malgun Gothic",sans-serif; color:var(--ink); background:var(--bg) }
 button { font:inherit; color:inherit; cursor:pointer; background:#fff; border:1px solid var(--line); border-radius:6px; padding:6px 14px }
 :focus-visible { outline:2px solid var(--blue); outline-offset:2px }
 header { background:#fff; border-bottom:1px solid var(--line); padding:12px 24px; display:flex; flex-wrap:wrap; gap:10px; align-items:center }
 header b { margin-right:auto } main { display:grid; grid-template-columns:200px minmax(0,1fr); gap:20px; padding:16px 24px 120px; max-width:1240px; margin:auto }
 nav { position:sticky; top:16px; align-self:start } nav div { display:flex; flex-wrap:wrap; gap:4px; margin:2px 0 10px }
 nav button { width:30px; padding:2px 0; font-size:12px } nav .done { background:#e4eaf4 } nav .here { border-color:var(--blue); box-shadow:0 0 0 1px var(--blue) }
 section { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px 20px; margin-bottom:14px }
 h1 { font-size:20px; margin:4px 0 8px } h2 { font-size:14px; margin:0 0 8px } .soft { color:var(--soft); font-size:13px }
 .wrap { overflow:auto; max-height:380px; margin:6px 0 16px } table { border-collapse:collapse; font-size:12px } td { border:1px solid var(--line); padding:2px 7px; white-space:nowrap }
 tr.hit td { background:#fde7b0 } .text { border-left:3px solid var(--line); padding:2px 12px; margin:10px 0; font-size:14px; overflow-wrap:anywhere; white-space:pre-wrap } mark { background:#fde7b0 }
 #bar { position:fixed; bottom:0; left:0; right:0; background:#fff; border-top:1px solid var(--line); padding:10px 24px; display:flex; flex-wrap:wrap; gap:8px; justify-content:center; align-items:center }
 #bar input { font:inherit; padding:6px 10px; width:300px; max-width:100%; border:1px solid #b9c0cc; border-radius:6px }
 .pick { font-weight:600; min-width:96px } .pick[aria-pressed=true] { color:#fff } #correct[aria-pressed=true]{background:var(--green)} #wrong[aria-pressed=true]{background:var(--red)} #unsure[aria-pressed=true]{background:var(--amber)}
 .same { border-color:var(--green) } .diff { border-color:var(--red) } summary { cursor:pointer; color:var(--blue) } [hidden]{display:none!important}
 @media (max-width:800px){ main{grid-template-columns:1fr; padding-bottom:180px} nav{position:static} }
</style></head><body>
<header><b>판정 71개 검수 <span class="soft" id="count"></span></b><button id="load">저장 파일 불러오기</button><input type="file" id="file" accept=".json" hidden><button id="save">결과 파일 저장</button></header>
<main><nav id="nav"></nav><div>
 <section><details id="guide" open><summary>판정 기준</summary>
  <p><b>비교했다:</b> 이 논문의 결과 표에 그 방법이 비교 대상으로 들어 있으면 맞음입니다. 논문 자신의 설정(ablation 행), backbone 이름, 지표 이름이거나 본문에서 언급만 했으면 틀림입니다.</p>
  <p><b>기반으로 했다:</b> 논문이 제안한 방법이 그것을 바탕으로 하거나 확장, 변형했다고 말하면 맞음입니다. 비교만 했거나, 다른 방법이 아니라 그 논문의 설정이나 학습 방식 이름이면 틀림입니다.</p>
  <p><b>정해 두지 않은 것:</b> 부품으로 가져다 쓴 모델을 "기반"으로 볼지는 규칙에 적혀 있지 않습니다. 생각하시는 기준대로 고르고 메모에 적어 주세요.</p>
  <p class="soft">단축키: 1 맞음, 2 틀림, 3 모르겠음, 왼쪽/오른쪽 화살표 이동. 고르면 Claude의 판정이 나타나며, 그 뒤에 바꿔도 처음 고른 판정은 따로 남습니다. 답은 이 브라우저에 자동 저장됩니다.</p></details></section>
 <section id="claim"></section><section id="claude" hidden></section><section id="proof"></section>
</div></main>
<div id="bar"><button id="prev">이전</button><button class="pick" id="correct">1 맞음</button><button class="pick" id="wrong">2 틀림</button><button class="pick" id="unsure">3 모르겠음</button><input id="note" aria-label="메모" placeholder="메모(선택)"><button id="next">다음</button></div>
<script>
const ITEMS = /*DATA*/, KEY = "oa_review_v1", $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const NAME = {correct:"맞음", wrong:"틀림", unsure:"모르겠음"};
let saved = JSON.parse(localStorage.getItem(KEY) || "{}"), at = Math.max(0, ITEMS.findIndex(x => !saved[x.id]?.verdict));
const store = () => localStorage.setItem(KEY, JSON.stringify(saved));
const done = () => ITEMS.filter(x => saved[x.id]?.verdict).length;
function mark(text, words) {
  const r = new RegExp("(?<![\\w-])(" + words.map(w => w.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&")).join("|") + ")(?![\\w-])", "gi");
  let out = "", from = 0;
  for (const m of text.matchAll(r)) { out += esc(text.slice(from, m.index)) + "<mark>" + esc(m[0]) + "</mark>"; from = m.index + m[0].length; }
  return out + esc(text.slice(from));
}
function nav() {
  $("count").textContent = `${done()} / ${ITEMS.length}`;
  const groups = {};
  ITEMS.forEach((x, i) => (groups[x.question] ??= []).push(i));
  $("nav").innerHTML = Object.entries(groups).map(([q, is]) => `<span class="soft">${esc(q)}</span><div>` + is.map(i =>
    `<button data-i="${i}" class="${saved[ITEMS[i].id]?.verdict ? "done" : ""} ${i === at ? "here" : ""}">${i + 1}</button>`).join("") + "</div>").join("");
}
function reveal() {
  const x = ITEMS[at], s = saved[x.id] || {};
  for (const v in NAME) $(v).setAttribute("aria-pressed", String(s.verdict === v));
  $("claude").hidden = !s.verdict;
  if (s.verdict) {
    $("claude").className = s.verdict === x.claude.verdict ? "same" : "diff";
    $("claude").innerHTML = `<h2>Claude의 판정: ${NAME[x.claude.verdict]} (${s.verdict === x.claude.verdict ? "같음" : "다름"})</h2>${esc(x.claude.reason)}` +
      (x.claude.same ? `<div class="soft">채점할 때는 같은 방법의 다른 표기로 보아 다른 항목과 합쳤습니다. 그렇게 보는 것이 틀렸으면 메모에 적어 주세요.</div>` : "") +
      `<div class="text">${esc(x.claude.quote)}</div>` + (s.first !== s.verdict ? `<div class="soft">처음 고른 판정: ${NAME[s.first]}</div>` : "");
  }
}
function show() {
  const x = ITEMS[at], who = x.written.map(w => `"${esc(w)}"`).join(", ");
  $("claim").innerHTML = `<div class="soft">${at + 1}번, 질문: ${esc(x.question)}</div><h1>${esc(x.proposed)} 논문은 ${who}${x.relation === "compared_with" ? "와(과) 비교했다" : "을(를) 기반으로 했다"}</h1>` +
    `<div>논문: ${esc(x.title)} <a href="https://arxiv.org/abs/${x.paper}" target="_blank" rel="noopener">${x.paper}</a></div>` +
    (x.aliases.length ? `<div class="soft">지식 베이스가 같은 방법으로 묶은 이름: ${x.aliases.slice(0, 12).map(esc).join(", ")}</div>` : "") +
    (x.reference ? `<div class="soft">참고문헌 제목: ${esc(x.reference)}</div>` : "");
  $("proof").innerHTML = "<h2>원문의 표</h2>" + (x.tables.length ? x.tables.map(t => `<div class="soft">${esc(t.caption || "표 제목을 찾지 못함")}</div><div class="wrap"><table>` +
      t.rows.map((r, i) => `<tr class="${t.hits.includes(i) ? "hit" : ""}">${r.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("") + "</table></div>").join("")
      : `<p class="soft">이 이름으로 시작하는 행을 표에서 찾지 못했습니다. 표가 본문 글자로 풀려 있을 수 있으니 아래 본문도 보세요.</p>`) +
    `<h2>원문의 본문</h2><div class="soft">이름이 나오는 곳 ${x.mentions}군데 가운데 ${x.texts.length}개를 보입니다. 부족하면 위의 논문 링크를 여세요.</div>` +
    x.texts.map(t => `<div class="text">${mark(t, x.find)}</div>`).join("");
  $("note").value = saved[x.id]?.note || "";
  document.querySelectorAll(".wrap").forEach(w => { const h = w.querySelector(".hit"); if (h) w.scrollTop = Math.max(0, h.offsetTop - 120); });
  nav(); reveal();
}
function go(i) { at = Math.min(ITEMS.length - 1, Math.max(0, i)); show(); $("claim").scrollIntoView({block: "start"}); }
function pick(v) { const id = ITEMS[at].id, s = saved[id] || {}; saved[id] = {...s, first: s.first || v, verdict: v}; store(); nav(); reveal(); $("claude").scrollIntoView({block: "center"}); }
for (const v in NAME) $(v).onclick = () => pick(v);
$("prev").onclick = () => go(at - 1); $("next").onclick = () => go(at + 1);
$("nav").onclick = e => { if (e.target.dataset.i) go(+e.target.dataset.i); };
$("note").oninput = e => { const id = ITEMS[at].id; saved[id] = {...saved[id], note: e.target.value}; store(); };
document.onkeydown = e => {
  if (e.target.id === "note" || e.ctrlKey || e.altKey || e.metaKey) return;
  if ("123".includes(e.key)) pick(Object.keys(NAME)[e.key - 1]);
  else if (e.key === "ArrowLeft") go(at - 1); else if (e.key === "ArrowRight") go(at + 1);
};
$("save").onclick = () => {
  const out = ITEMS.filter(x => saved[x.id]?.verdict || saved[x.id]?.note).map(x => ({question_id: x.qid, item: x.id.slice(x.qid.length + 1),
    first: saved[x.id].first || null, verdict: saved[x.id].verdict || null, note: saved[x.id].note || ""}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "oa_human.json"; a.click();
};
$("load").onclick = () => $("file").click();
$("file").onchange = async e => {
  try {
    for (const r of JSON.parse(await e.target.files[0].text())) saved[`${r.question_id}|${r.item}`] = {first: r.first, verdict: r.verdict, note: r.note};
    store(); show();
  } catch { alert("읽을 수 없는 파일입니다."); }
};
show();
</script></body></html>"""


def agreement(pairs: list, rounds: int = 10000) -> dict:
    """(Claude, 사람) 쌍의 일치율과 Cohen's kappa. 구간은 항목 단위 부트스트랩 95%."""
    def rates(sample):
        same = sum(a == b for a, b in sample) / len(sample)
        left, right = (collections.Counter(p[i] for p in sample) for i in (0, 1))
        chance = sum(left[v] * right[v] for v in left) / len(sample) ** 2
        return same, (same - chance) / (1 - chance) if chance < 1 else 1.0
    rng = random.Random(0)
    boot = [rates([rng.choice(pairs) for _ in pairs]) for _ in range(rounds)]
    out = {"items": len(pairs), "table": {f"Claude {a} / 사람 {b}": n for (a, b), n in sorted(collections.Counter(pairs).items())}}
    for i, name in enumerate(("agree", "kappa")):
        d = sorted(b[i] for b in boot)
        out[name] = [round(x, 3) for x in (rates(pairs)[i], d[int(.025 * rounds)], d[int(.975 * rounds) - 1])]
    return out


def report() -> None:
    import oa_compare as oa
    judged = oa.load(oa.JUDGED)
    human = {(h["question_id"], h["item"]): h for h in oa.load(RUNS / "oa_human.json")}
    keys = [(j["question_id"], j["item"]) for j in judged]
    assert set(keys) == set(human) and all(h["verdict"] for h in human.values())
    claude = {(j["question_id"], j["item"]): j["verdict"] for j in judged}
    main_of = {(j["question_id"], j["item"]): (j["question_id"], j.get("same_as", j["item"])) for j in judged}
    kb, questions, given, (old, _, _) = oa.build()
    given = oa.merged(given, judged)
    kinds = {q["id"]: oa.kb_ask.RELATIONS[q["gold_plan"]["tool"]][0] for q in questions}
    result = {"agreement_first": {}, "agreement_final": {}, "scores": {}}
    for kind in ("all", "compared_with", "builds_on"):
        mine = [k for k in keys if kind in ("all", kinds[k[0]])]
        for stage in ("first", "verdict"):
            result["agreement_first" if stage == "first" else "agreement_final"][kind] = agreement([(claude[k], human[k][stage]) for k in mine])
    variants = {"claude": claude, "human": {k: human[k]["verdict"] for k in keys}, "human_first": {k: human[k]["first"] for k in keys},
                "settled": {k: human[k].get("settled", human[k]["verdict"]) for k in keys},
                "둘이 갈린 항목은 모르겠음": {k: claude[k] if claude[k] == human[k]["verdict"] else "unsure" for k in keys}}
    for name, new in variants.items():
        verdict = {q["id"]: dict(old[q["id"]]) for q in questions}
        for q, item in keys:  # 같은 방법으로 합친 항목은 대표 항목의 판정을 씁니다
            q, item = main_of[q, item]
            verdict[q].setdefault(item, new.get((q, item)) or next(new[k] for k in keys if main_of[k] == (q, item)))
        result["scores"][name] = {kind: oa.table(given, verdict, [q for q in oa.QIDS if kind in ("all", kinds[q])])
                                  for kind in ("all", "compared_with", "builds_on")}
    (RUNS / "oa_human_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
        sys.exit()
    data = items()
    out = RUNS / "oa_review.html"
    out.write_text(PAGE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    missing = [x["id"] for x in data if not x["tables"] and not x["texts"]]
    lost = [x["id"] for x in data if not any(x["claude"]["quote"].strip()[:40] in t for t in x["texts"])
            and not x["claude"]["quote"].startswith("|")]
    print(f"{out.relative_to(ROOT)}: {len(data)}개. 원문이 하나도 안 붙은 항목 {missing}, 근거 문장이 빠진 항목 {lost}")

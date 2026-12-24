"""위키(wiki/text_all) 논문 페이지의 결과 표를 원문 표(raw/parsed)와 대조합니다. 모델은 쓰지 않습니다.

  python experiments/wiki_audit.py                항목마다 판정을 내고 eval/runs/wiki_audit/audit.jsonl에 저장
  python experiments/wiki_audit.py --selftest 1   확정한 항목 60개를 원문 줄과 함께 보이고, 오류 60개를 넣어 찾는지 봄(끝 숫자는 seed)

항목 하나는 위키 표의 한 줄입니다. 값을 한 줄에 하나씩 적은 표는 지표와 값만 다른 줄을 한 항목으로 묶습니다.
항목이 적은 표 번호의 원문 표에서, 지표 이름까지 모두 같은 줄과 열 묶음을 찾고 다섯 가지를 봅니다.
  value      지표마다 값이 같은 원문 줄이 있는가
  direction  그 열 묶음, 줄, 표 제목의 검색 방향이 위키와 같은가. 원문에 방향이 없으면 text-to-video로 봄
  dataset    그 열 묶음(또는 구역, 줄, 표 제목)의 데이터셋이 위키와 같은가
  setting    위키의 설정에 적힌 말이 그 논문 표의 다른 줄에만 있지는 않은가. 모델 크기(B/32 등)는 원문 줄에 있어야 함
  method     원문 줄이 다른 논문의 방법이 아닌가
모두 ok면 confirmed, 하나라도 확인하지 못하면 read(사람이나 Claude가 원문을 읽어야 함)입니다.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import names, tables as T  # noqa: E402

WIKI, PARSED = ROOT / "wiki/text_all", ROOT / "raw/parsed"
OUT = ROOT / "eval/runs/wiki_audit"
DATASETS = json.loads((ROOT / "kb/kb.json").read_text(encoding="utf-8"))["datasets"]
NUM = re.compile(r"[*{~≈]*\s*(\d+(?:[.,]\d+)?)\s*(?:±\s*[\d.]+)?\s*%?\s*(?:\(.*\))?[*}†‡]*")
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def metric(label: str):
    """열 이름이나 지표 칸을 R1, R5, MdR, MnR, SUM 같은 이름으로. 지표가 아니면 None."""
    l = re.sub(r"\\color\[rgb\]\{[^}]*\}|\\[a-z]+|[↑↓{}$*%()_\s]", " ", label.lower())
    l = re.sub(r"\s+", " ", re.sub(r"[()\[\]:]", " ", l)).strip()
    l = re.sub(r"^(t2v|v2t|text to video|video to text|tvr|vtr)[ \-]*", "", l)
    m = re.fullmatch(r"(?:r|rank|recall|top|hit)?[ \-]*@? ?(1|3|5|10|50|100)(?: ?acc(?:uracy)?\.?)?", l)
    if m and not l.isdigit():
        return f"R{m[1]}"
    for name, rx in (("MdR", r"md ?r|med ?r|median(?: rank)?|mdr rank"), ("MnR", r"mn ?r|mean ?r|mean rank"),
                     ("SUM", r"r?[ \-]*sum|sumr|r ?sum"), ("AVG", r"avg\.?|mean|average|mr|mean recall|average recall"),
                     ("ACC", r"acc(?:uracy)?\.?"), ("MAP", r"map")):
        if re.fullmatch(rx, l):
            return name
    return None


def number(cell: str):
    m = NUM.fullmatch(cell.strip())
    return float(m[1].replace(",", ".")) if m else None


def direction_of(text: str):
    k = re.sub(r"\\(right|longright|to)[a-z]*|\\Longrightarrow|→|⇒|->|–|—", " to ", text)
    k = re.sub(r"[^a-z0-9]+", " ", k.lower())
    t2v = re.search(r"\b(t2v|tvr|t2i|text (?:to )?(?:video|image)|t v|t to v)\b", k)
    v2t = re.search(r"\b(v2t|vtr|i2t|(?:video|image) (?:to )?text|v to t)\b(?! retriev)|\b(?:video|image) to text\b", k)
    return None if bool(t2v) == bool(v2t) else ("t2v" if t2v else "v2t")


def datasets_of(text: str) -> set:
    k, hits = names.key(text), {}
    for d, labels in DATASETS.items():
        found = [x for x in {names.key(l) for l in labels} | {d} if len(x) > 3 and x in k]
        if found:
            hits[d] = max(found, key=len)
    return {d for d, m in hits.items() if not any(m != o and m in o for o in hits.values())}


def tokens(text: str) -> set:
    """설정에서 견줄 것: 숫자가 든 말(9k, 1k-A, B/32, 6-15)과 대문자가 든 이름. 표기 차이를 줄여 놓습니다."""
    t = re.sub(r"\\[a-z]+|[{}_$*†‡]", "", text.translate(SUB)).lower()
    t = re.sub(r"(\d)\s*(\+|/|,|-)\s*(\d)", r"\1 \3", t)
    return {re.sub(r"(\d+)000$", r"\1k", w) for w in re.findall(r"[a-z]*\d+(?:\.\d+)?[a-z]*|[a-z][a-z+]{2,}", t)}


KEYS = ("value", "direction", "dataset", "setting", "method")
STOP = set("""ours our proposed method model baseline standard text video retrieval the and with for from training train trained test testing set split
splits data dataset table results validation val none yes evaluation official full pretrain pretraining pretrained using videos zero shot finetuned
finetune finetuning end metric value setting captions caption pairs applied inference main fine tuning tune split_ only""".split())


def wiki_items(page: Path) -> list:
    """위키 논문 페이지의 항목들. {line, section, attrs{열: 값}, values{지표: 값}, tables[표 번호]}"""
    items, sec, hdr = [], [], None
    title = page.read_text(encoding="utf-8").split("\n", 1)[0]
    for n, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        h = re.match(r"(#+) (.+)", line)
        if h:
            sec = sec[:len(h[1]) - 1] + [h[2]]
        if not line.startswith("|"):
            hdr = None
            continue
        c = T.cells(line)
        if hdr is None:
            hdr = c
            continue
        if all(re.fullmatch(r"[-: ]*", x) for x in c):
            continue
        attrs, values = {}, {}
        named = next((metric(x) for h_, x in zip(hdr, c) if re.fullmatch(r"metrics?( name)?", h_.lower().strip("* ")) and metric(x)), None)
        for h_, x in zip(hdr, c):
            m = metric(h_)
            if m and number(x) is not None:
                values[m] = number(x)
            elif re.match(r"(value|result|score|performance)", h_.lower().strip("* ")) and number(x) is not None:
                values[named or "?"] = number(x)
            elif not m and not re.fullmatch(r"metrics?( name)?", h_.lower().strip("* ")):
                attrs[h_.strip("* ")] = x
        if not values:
            continue
        found = re.findall(r"Tables?\.?\s*(\d+|[IVX]+)", " ".join(attrs.values())) or re.findall(r"Table\.?\s*(\d+|[IVX]+)", " ".join(sec[-1:]))
        item = {"page": page.stem, "lines": [n], "section": " / ".join(sec[1:]), "attrs": attrs, "values": values, "title": title,
                "tables": list(dict.fromkeys(found))}
        last = items[-1] if items else None
        if named and last and last["attrs"] == attrs and last["section"] == item["section"] and not set(last["values"]) & set(values):
            last["values"].update(values)
            last["lines"].append(n)
        else:
            items.append(item)
    return items


def source_records(text: str) -> list:
    """원문 표의 줄 x 열 묶음. {table, caption, label, group, section, values}"""
    out = []
    for t in T.tables(text):
        above, hdr, groups, section = [], None, [], ""
        for row in t["rows"]:
            ms = [metric(c) for c in row]
            if sum(m is not None for m in ms) >= 1 and not any(re.fullmatch(r"\d+\.\d+.*", c) for c in row):
                hdr, groups, cur = row, [], None
                for i, m in enumerate(ms):
                    if m is None:
                        continue
                    if cur is None or m in cur["cols"]:
                        cur = {"cols": {}, "at": i}
                        groups.append(cur)
                    cur["cols"][m] = i
                over = T.names_for(above, len(groups), set(DATASETS)) if above else [None] * len(groups)
                for g, o in zip(groups, over):
                    own = {direction_of(hdr[i]) for i in g["cols"].values()} - {None}
                    g["name"] = o or (own.pop() if len(own) == 1 else "")
                continue
            nums = [T.value(c) for c in row]
            if hdr is None or sum(x is not None for x in nums) == 0 or len([c for c in row if c]) <= 1:
                above = row
                if len([c for c in row if c]) <= 2:
                    section = " ".join(c for c in row if c)
                continue
            first = min(g["at"] for g in groups)
            for shift in dict.fromkeys((0, len(row) - len(hdr))):
                label = " | ".join(c for c in row[:max(first + shift, 1)] if c)
                for g in groups:
                    vals = {m: T.value(row[i + shift]) for m, i in g["cols"].items() if 0 <= i + shift < len(row)}
                    vals = {m: v for m, v in vals.items() if v is not None}
                    if vals:
                        out.append({"table": t["number"], "caption": t["caption"], "label": label, "group": g["name"],
                                    "ngroups": len(groups), "section": section, "values": vals, "shift": shift, "row": " | ".join(row)})
    return out


def words_of(r: dict) -> set:
    return tokens(f'{r["label"]} ; {r["section"]} ; {r["caption"]} ; {r["group"]}')


def split_numbers(text: str) -> set:
    return {w for w in tokens(re.sub(r"(\d),(\d{3})", r"\1\2", text)) if w[0].isdigit()}


def digits(text: str) -> set:
    return set(re.findall(r"\d+", re.sub(r"\[\d+\]", "", text.translate(SUB))))


def check(item: dict, records: list, paragraphs: tuple = ()) -> dict:
    attrs = " ; ".join(v for k, v in item["attrs"].items() if not re.match(r"evidence|source", k.lower()))
    method = next((v for k, v in item["attrs"].items() if re.match(r"method|model", k.lower())), "")
    data = " ; ".join(v for k, v in item["attrs"].items() if re.search(r"train|data", k.lower()) and "split" not in k.lower())
    last = item["section"].split(" / ")[-1]
    want_dir = direction_of(attrs) or direction_of(item["section"])
    want_set = datasets_of(attrs) or datasets_of(last)
    # 분할 칸의 숫자는 이 줄에 있거나, 그 데이터셋을 말하는 본문 문단에 있어야 함. 9k, 1k-A 같은 MSR-VTT 분할은 다른 데이터셋에 쓸 수 없음
    splits = " ; ".join(v for k, v in item["attrs"].items() if "split" in k.lower() or "setting" in k.lower())
    split = split_numbers(splits)
    about = set().union(*(split_numbers(p) for p in paragraphs if want_set & datasets_of(p)), set())
    vocabulary = set().union(*(words_of(r) for r in records)) if records else set()
    backbone = set(re.findall(r"[bl]\W?(?:16|32|14)\b", attrs.lower()))
    full = [r for r in records if all(r["values"].get(m) == v for m, v in item["values"].items())]
    cited = [r for r in full if not item["tables"] or r["table"] in item["tables"]]
    best = None
    for r in cited or full:
        where = f'{r["group"]} ; {r["section"]} ; {r["label"]}'
        d = direction_of(r["group"] or "") or direction_of(r["label"]) or direction_of(r["caption"])
        s = datasets_of(r["group"] or "") or datasets_of(f'{r["section"]} ; {r["label"]}') or datasets_of(r["caption"])
        have = words_of(r)
        # 이 표의 다른 줄에는 있는데 이 줄에는 없는 말, 또는 이 줄에 적힌 것과 다른 모델 크기
        miss = sorted(w for w in (tokens(attrs) - have - STOP) & vocabulary if not w.isdigit())
        # 방법 이름 속 숫자(B6-15,49 등)는 원문 줄의 이름에도 있어야 함. 인용 번호는 제외
        miss += sorted(w for w in digits(method) - digits(f'{r["label"]} ; {r["section"]} ; {r["caption"]}') if w not in miss)
        # 방법 이름의 w/o와 분할 칸의 full, 1k-A, 1k-B는 이 줄이나 표 제목에 그대로 있어야 함
        printed = f'{where} ; {r["row"]} ; {r["caption"]}'.lower()
        if ("w/o" in method.lower()) != ("w/o" in r["label"].lower()):
            miss.append("w/o")
        miss += sorted(w for w in set(re.findall(r"full clean|full|1k-?[ab]", splits.lower())) if w not in printed)
        # 학습 데이터 칸의 말은 이 줄이나 표 제목에 있어야 함
        miss += sorted(tokens(data) - have - STOP - set(miss))
        miss += sorted(w for w in split - have - set(miss) if w not in about or (w in ("7k", "9k") and want_set != {"msrvtt"}))
        named = set(re.findall(r"[bl]\W?(?:16|32|14)\b", (where + r["caption"]).lower()))
        if backbone and re.sub(r"\W", "", "".join(sorted(backbone))) not in {re.sub(r"\W", "", n) for n in named}:
            miss.append("backbone")
        lead = tokens(re.split(r" \| ", r["label"])[0])
        ours = "ours" in lead or not lead - STOP or bool(lead & tokens(method + " " + item["title"]) - (STOP - {"ours"}))
        res = {"value": "ok" if cited else "other_table",
               "direction": "ok" if (d or "t2v") == (want_dir or "t2v") else "MISMATCH",
               "dataset": "ok" if s & want_set else ("unstated" if not s or not want_set else "MISMATCH"),
               "setting": "ok" if not miss else "check", "method": "ok" if ours else "check", "missing": miss, "source": r}
        key = (sum(res[k] == "ok" for k in KEYS), -len(miss))
        if best is None or key > best[0]:
            best = (key, res)
    if best is None:
        near = max(records, key=lambda r: (sum(r["values"].get(m) == v for m, v in item["values"].items()),
                                           r["table"] in item["tables"]), default=None)
        res = {k: "-" for k in KEYS} | {"value": "MISMATCH", "missing": [], "source": near}
    else:
        res = best[1]
    res["status"] = "confirmed" if all(res[k] == "ok" for k in KEYS) else "read"
    return {**item, "want": [want_dir, sorted(want_set)], **res}


def run() -> list:
    out = []
    for page in sorted((WIKI / "papers").glob("*.md")):
        text = (PARSED / f"{page.stem}.md").read_text(encoding="utf-8")
        records, paragraphs = source_records(text), tuple(text.split("\n\n"))
        out += [check(i, records, paragraphs) for i in wiki_items(page)]
    return out


def swap(item: dict, others: list, kind: str, rng) -> dict | None:
    """항목에 오류 하나를 넣습니다. 넣을 수 없으면 None."""
    new = {**item, "attrs": dict(item["attrs"]), "values": dict(item["values"])}
    if kind == "value":
        m = rng.choice(sorted(new["values"]))
        new["values"][m] = round(new["values"][m] + rng.choice([-1, 1]) * rng.choice([0.1, 0.3, 1, 3]), 2)
        return new
    if kind == "direction":
        flip = {"t2v": "Video-to-Text", "v2t": "Text-to-Video"}
        d = item["want"][0]
        if not d:
            return None
        cols = [k for k, v in new["attrs"].items() if direction_of(v)]
        if cols:
            new["attrs"][cols[0]] = flip[d]
        else:
            new["section"] = " / ".join(item["section"].split(" / ")[:-1] + [flip[d] + " Retrieval on " + " ".join(item["want"][1])])
        return new
    # 같은 논문의 다른 줄에서 같은 칸의 이름을 가져옵니다
    picks = [(k, o["attrs"][k]) for o in others for k in new["attrs"] if k in o["attrs"] and o["attrs"][k] != new["attrs"][k]
             and not re.match(r"evidence|source|e2e", k.lower()) and not direction_of(o["attrs"][k])]
    if not picks:
        return None
    k, v = rng.choice(sorted(set(picks)))
    new["attrs"][k] = v
    return new


def selftest(seed: int) -> None:
    """확정된 항목에서 60개를 뽑아 보여 주고, 확정된 항목에 오류 60개를 넣어 찾는지 봅니다."""
    import random
    rng, items = random.Random(seed), run()
    good = [i for i in items if i["status"] == "confirmed"]
    text = {p: (PARSED / f"{p}.md").read_text(encoding="utf-8") for p in {i["page"] for i in items}}
    source = {p: (source_records(t), tuple(t.split("\n\n"))) for p, t in text.items()}
    for i in rng.sample(good, min(60, len(good))):
        s = i["source"]
        print(i["page"], i["lines"][0], "|", " ; ".join(i["attrs"].values())[:120], "|", i["values"], "<=", f'T{s["table"]}', s["group"], "|", s["section"][:30], "|", s["row"][:110])
    for kind in ("direction", "setting", "value"):
        done = found = 0
        while done < 20:
            i = rng.choice(good)
            bad = swap(i, [o for o in items if o["page"] == i["page"]], kind, rng)
            if bad is None or len(bad["values"]) < 2:      # 값이 하나면 바꾼 말도 우연히 사실일 수 있음
                continue
            done += 1
            r = check(bad, *source[i["page"]])
            found += r["status"] != "confirmed"
            if r["status"] == "confirmed":
                print("놓침", kind, i["page"], i["lines"][0], bad["attrs"], bad["values"], "<=", r["source"]["row"][:100])
        print("주입", kind, f"{found}/{done}")


def main() -> None:
    from collections import Counter
    sys.stdout.reconfigure(encoding="utf-8")
    if "--selftest" in sys.argv:
        return selftest(int(sys.argv[-1]))
    items = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")
    print(len(items), "항목,", sum(len(i["lines"]) for i in items), "줄", Counter(i["status"] for i in items))
    for k in KEYS:
        print(k, dict(Counter(i[k] for i in items)))


if __name__ == "__main__":
    main()

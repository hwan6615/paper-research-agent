"""지식 그래프의 결과(kb/kb.json의 results)를 원문 표(raw/parsed)와 대조합니다. 모델은 쓰지 않습니다.

  python experiments/kb_audit.py                결과마다 판정을 내고 eval/runs/kb_audit/audit.jsonl에 저장
  python experiments/kb_audit.py --selftest 1   확정한 결과에 오류 60개를 넣어 찾는지 봄(끝 숫자는 seed)
  python experiments/kb_audit.py --missing      그 논문의 줄인데 그래프에 더 높은 R@1이 없는 데이터셋과 방향을 찾음

대조 규칙은 wiki_audit.py의 check를 그대로 씁니다. 거기에 더해 결과의 방법, 데이터셋, 방향을 자리표가 아닌 값으로 넘기고,
dataset이 원문에서 확인되지 않거나(unstated) 방향이 이미지-텍스트인 결과는 확정하지 않습니다.
모두 ok면 confirmed, 하나라도 확인하지 못하면 read(사람이나 Claude가 원문을 읽어야 함)입니다.
"""
import json
import random
import sys
from collections import Counter

import wiki_audit as W

OUT = W.ROOT / "eval/runs/kb_audit"
KB = json.loads((W.ROOT / "kb/kb.json").read_text(encoding="utf-8"))


def item(n: int, r: dict) -> dict:
    values = {W.metric(k): float(r[k]) for k in ("R@1", "R@5", "R@10") if r.get(k)}
    label = KB["methods"][r["method"]]
    return {"page": r["paper"], "lines": [n], "section": "", "title": " ; ".join([label["label"], *label["aliases"]]),
            "attrs": {"Method": r["setting"], "Dataset": r["dataset"], "Split": r["split"], "Direction": r["direction"], "Evidence": r["table"]},
            "values": values, "tables": W.re.findall(r"\d+", r["table"])[:1]}


def sources() -> dict:
    out = {}
    for p in KB["papers"]:
        t = (W.PARSED / f"{p}.md").read_text(encoding="utf-8")
        out[p] = (W.source_records(t), tuple(t.split("\n\n")))
    return out


def check(i: dict, source: dict) -> dict:
    r = W.check(i, *source[i["page"]])
    where = " ".join(str(r["source"][k]) for k in ("group", "section", "label", "caption")) if r["source"] else ""
    if r["status"] == "confirmed" and W.re.search(r"image|I2T|T2I|audio", where + i["attrs"]["Dataset"], W.re.I):
        r["status"] = "read"
    if r["status"] == "confirmed":
        first, setting = r["source"]["label"].split(" | ")[0], i["attrs"]["Method"]
        about = " ".join([r["source"]["row"], r["source"]["section"], r["source"]["caption"]])
        extra = W.tokens(first) - W.tokens(f'{setting} ; {i["title"]}') - W.STOP          # 원문 줄의 이름에만 있는 말
        extra |= W.tokens(setting) - W.tokens(f'{about} ; {i["title"]}') - W.STOP         # 설정에만 있는 말
        extra |= {m for m in W.re.findall(r"\(\w{1,2}\)", first) if m not in setting}    # PO(M)의 (M)처럼 짧은 구분
        if extra or [first.count(m) for m in "*†‡"] != [setting.count(m) for m in "*†‡"]:
            r["status"], r["missing"] = "read", sorted(extra) or ["표시(*†‡)"]
    return r


def missing(source: dict) -> list:
    """그 논문 자신의 줄에서, 그래프보다 R@1이 높은 (데이터셋, 방향)을 찾습니다. 표의 데이터셋이나 방향을 읽지 못하면 놓칠 수 있습니다."""
    out = []
    for p, (records, _) in source.items():
        have, names_ = {}, set()
        for r in KB["results"]:
            if r["paper"] == p:
                k = (r["dataset_key"], "v2t" if r["direction"].startswith("video") else "t2v")
                have[k] = max(have.get(k, 0), float(r["R@1"]))
                m = KB["methods"][r["method"]]
                names_ |= {a.lower() for a in [m["label"], *m["aliases"]]}
        best = {}
        for x in records:
            first = x["label"].split(" | ")[0].lower()
            if x["shift"] or "R1" not in x["values"] or not ("ours" in first or any(a in first for a in names_ if len(a) > 3)):
                continue
            where = [x["group"] or "", x["section"], x["caption"]]
            d = next((W.direction_of(w) for w in where if W.direction_of(w)), "t2v")
            for ds in next((W.datasets_of(w) for w in where if W.datasets_of(w)), {"?"}):
                if x["values"]["R1"] > best.get((ds, d), (0,))[0]:
                    best[ds, d] = (x["values"]["R1"], f'T{x["table"]}', x["row"][:120])
        out += [(p, *k, have.get(k), *v) for k, v in sorted(best.items()) if v[0] > have.get(k, 0)]
    return out


def selftest(items: list, source: dict, seed: int) -> None:
    rng = random.Random(seed)
    good = [i for i in items if i["status"] == "confirmed"]
    for kind in ("direction", "setting", "value"):
        done = found = 0
        while done < 20:
            i = rng.choice(good)
            bad = W.swap(i, [o for o in items if o["page"] == i["page"]], kind, rng)
            if bad is None:
                continue
            done += 1
            r = check(bad, source)
            found += r["status"] != "confirmed"
            if r["status"] == "confirmed":
                print("놓침", kind, i["page"], i["lines"][0], bad["attrs"], bad["values"], "<=", r["source"]["row"][:100])
        print("주입", kind, f"{found}/{done}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    source = sources()
    items = [check(item(n, r), source) for n, r in enumerate(KB["results"])]
    if "--selftest" in sys.argv:
        return selftest(items, source, int(sys.argv[-1]))
    if "--missing" in sys.argv:
        for m in missing(source):
            print(*m, sep=" | ")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")
    print(len(items), "결과", dict(Counter(i["status"] for i in items)))
    for k in W.KEYS:
        print(k, dict(Counter(i[k] for i in items)))


if __name__ == "__main__":
    main()

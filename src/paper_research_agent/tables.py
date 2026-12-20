"""원문의 Markdown 표에서 R@1, R@5, R@10을 코드로 읽습니다. 모델 호출은 없습니다.

모델이 넓은 표의 열을 잘못 읽은 경우(VindLU 표 4의 평균 열)에 씁니다.
- 머리 행에서 R@1/R@5/R@10 열을 찾고, R@1이 나올 때마다 새 묶음(데이터셋이나 방향)으로 봅니다.
- 데이터 행은 셀이 합쳐져 칸이 밀려 있을 수 있어, 여러 위치로 밀어 보고 모든 묶음에서
  R@1 <= R@5 <= R@10 <= 100이 되는 위치가 하나뿐일 때만 읽습니다. 애매하면 읽지 않습니다.
"""
import re

from .blocks import attach_captions, blocks

R1 = re.compile(r"(?<![a-z0-9])(r@?|rank@?|recall@?)1(?![0-9])")
R5 = re.compile(r"(?<![a-z0-9])(r@?|rank@?|recall@?)5(?![0-9])")
R10 = re.compile(r"(?<![a-z0-9])(r@?|rank@?|recall@?)10(?![0-9])")
EMPTY = {"-", "–", "—", "", "n.a", "n.a.", "n/a", "na"}  # 값이 없다는 표시
DIRECTIONS = {"texttovideo": "text-to-video", "t2v": "text-to-video", "videototext": "video-to-text",
              "v2t": "video-to-text", "textvideo": "text-to-video", "videotext": "video-to-text",
              "tvr": "text-to-video", "vtr": "video-to-text", "texttovideoretrieval": "text-to-video",
              "videototextretrieval": "video-to-text"}


def cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def value(cell: str):
    """첫 숫자. ± 편차와 -는 없음."""
    cell = re.sub(r"_?\{?\\pm\s*\d+(\.\d+)?\}?|±\s*\d+(\.\d+)?", " ", cell)
    found = re.search(r"(?<![\w.])\d+(?:\.\d+)?", cell)
    return float(found.group()) if found else None


def is_text(cell: str) -> bool:
    """방법 이름 칸인지. 'ClipBERT [32]'는 글자, '17M'이나 '1\\to 4'는 설정 값입니다."""
    return bool(re.search(r"[A-Za-z]{2,}", re.sub(r"\\[a-z]+", " ", cell)))


def label_of(cell: str) -> str:
    return re.sub(r"\\[a-z]+|[↑↓{}$]", " ", cell.lower()).strip()


def tables(source: str) -> list:
    """[{'number': '4', 'caption': ..., 'rows': [[셀]]}]"""
    found = []
    # IEEE 형식은 표 제목을 'TABLE II:'처럼 대문자로 씁니다(RoME). 제목 붙이기(rag.attach_captions)는
    # 'Table'만 받으므로 여기서만 바꿔 넘깁니다. 조건 1의 원문 조각은 측정이 끝나 그대로 둡니다.
    source = re.sub(r"^TABLE(?=\s*[\dIVX]+\b)", "Table", source, flags=re.M)
    for kind, content in attach_captions(blocks(source)):
        if kind != "table":
            continue
        lines = content.split("\n")
        caption = lines[0] if not lines[0].startswith("|") else ""
        number = re.match(r"Table\s*\.?\s*([\dIVX]+)", caption)
        found.append({"number": number.group(1) if number else None, "caption": caption,
                      "rows": [cells(l) for l in lines if l.startswith("|")]})
    return found


def groups_of(header: list) -> list:
    """머리 행에서 묶음마다 (R@1 열, R@5 열 또는 None, R@10 열 또는 None)."""
    labels = [label_of(c) for c in header]
    starts = [i for i, l in enumerate(labels) if R1.search(l)]
    result = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(labels)
        r5 = next((i for i in range(start + 1, end) if R5.search(labels[i])), None)
        r10 = next((i for i in range(start + 1, end) if R10.search(labels[i])), None)
        result.append((start, r5, r10))
    return result


def names_for(above: list, count: int, datasets: set) -> list:
    """머리 위 줄의 셀에서 묶음 이름(데이터셋 또는 방향). 개수가 묶음 수와 같을 때만."""
    picked = []
    for cell in above:
        # 'Text \Longrightarrow Video' -> textvideo
        k = re.sub(r"[^a-z0-9]", "", re.sub(r"\\[a-z]+|\(.*?\)", "", cell.lower()))
        if k in DIRECTIONS:
            picked.append(DIRECTIONS[k])
        elif k and any(k.startswith(d) for d in datasets):
            picked.append(cell)
    if len(picked) == count:
        return picked
    # 데이터셋 목록에 없는 이름(MV-test3k)도 있어, 비지 않은 칸 수가 맞으면 그대로 씁니다(첫 칸은 열 이름일 수 있음).
    filled = [c for c in above if c]
    if len(filled) == count:
        return filled
    if len(filled) == count + 1:
        return filled[1:]
    return [None] * count


def read_row(row: list, groups: list):
    """(위치, 묶음별 값) 또는 None. 위치는 '행의 칸 = 머리의 칸 + 위치'."""
    span = [i for g in groups for i in g if i is not None]
    fits = []
    for shift in range(-(max(span) + 1), len(row)):
        values, ok = [], True
        for g in groups:
            v = [value(row[i + shift]) if i is not None and 0 <= i + shift < len(row) else None for i in g]
            present = [x for x in v if x is not None]
            if not present and all(i is None or not 0 <= i + shift < len(row) or row[i + shift].strip().lower() in EMPTY
                                   for i in g):
                values.append(v)  # 이 묶음은 '-'로 비어 있음
                continue
            if len(present) < 2 or present != sorted(present) or max(present) > 100:
                ok = False
                break
            values.append(v)
        if ok and any(x is not None for v in values for x in v):
            fits.append((sum(x is not None for v in values for x in v), shift, values))
    # 한 칸 밀어도 두 값이 순서대로 남는 경우가 있어, 값이 가장 많이 채워지는 위치들을 돌려줍니다.
    return [(f[1], f[2]) for f in fits if f[0] == max(x[0] for x in fits)]


def named_setting(cells_: list, heads: list) -> str:
    """설정 칸에 열 이름을 붙입니다: ['5M', '4', '15'] -> '#Data 5M, #Frames 4, Time 15'.
    셀이 합쳐져 칸 수가 열 수와 다르면 어느 열인지 모르므로 값 뒤에 열 이름 후보만 적습니다."""
    if not cells_:
        return ""
    if len(cells_) == len(heads):
        return ", ".join(f"{h} {c}" for h, c in zip(heads, cells_))
    # 열 이름 후보만 붙였더니 모델이 값과 열을 임의로 짝지었습니다(25M 82를 82 frames로). 모른다는 것을 분명히 적습니다.
    if not heads:
        return " ".join(cells_)
    return (f"{', '.join(cells_)} (merged cells: these values belong to some of the columns {', '.join(heads)}; "
            f"which value belongs to which column is unknown)")


def read(source: str, number: str, datasets: set) -> list:
    """표 하나의 모든 행. [{'label', 'setting', 'group', 'R@1', 'R@5', 'R@10'}]"""
    table = next((t for t in tables(source) if t["number"] == number), None)
    if not table:
        return []
    rows = table["rows"]
    head = next((i for i, r in enumerate(rows) if groups_of(r)), None)
    if head is None:
        return []
    groups = groups_of(rows[head])
    # 첫 지표 열 앞의 머리 칸 중 방법 이름 열이 아닌 것이 설정 열입니다(VindLU 표 4의 #Data, #Frames, Time).
    heads = [c for c in rows[head][:min(g[0] for g in groups)]
             if c and not re.fullmatch(r"(methods?|models?|approach(es)?|name)", label_of(c))]
    group_names = names_for(rows[head - 1], len(groups), datasets) if head > 0 else [None] * len(groups)
    candidates = [read_row(row, groups) for row in rows[head + 1:]]
    # 위치가 하나로 정해지는 행들이 가장 많이 쓴 위치. 애매한 행(n.a로 한 묶음이 빈 행)은 이 위치일 때만 읽습니다.
    sure = [c[0][0] for c in candidates if len(c) == 1]
    common = max(set(sure), key=sure.count) if sure else None
    result, label = [], None
    for row, fits in zip(rows[head + 1:], candidates):
        if len(fits) > 1:
            fits = [f for f in fits if f[0] == common]
        if len(fits) != 1:
            continue
        shift, values = fits[0]
        first_metric = min(g[0] for g in groups) + shift
        leading = [c for c in row[:max(0, first_metric)] if c]
        # 첫 칸이 글자면 새 방법의 행, 아니면 앞 방법의 이어지는 행(합쳐진 셀)입니다.
        if leading and is_text(leading[0]):
            label, setting = leading[0], named_setting(leading[1:], heads)
        else:
            setting = named_setting(leading, heads)
        for name, v in zip(group_names, values):
            if all(x is None for x in v):
                continue
            result.append({"label": label or "", "setting": setting, "group": name,
                           "R@1": v[0], "R@5": v[1], "R@10": v[2]})
    return result

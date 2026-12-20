"""표 읽기가 쓰는 조각 나누기. ontology-llm-wiki의 rag.py에서 blocks()와 attach_captions()만 그대로 옮겼습니다."""
import re


def blocks(text: str) -> list:
    """(종류, 내용) 목록. 종류는 heading / table / caption / text."""
    result, table = [], []
    for line in text.split("\n"):
        if line.startswith("|"):
            table.append(line)
            continue
        if table:
            result.append(("table", "\n".join(table)))
            table = []
        if not line.strip():
            continue
        if line.startswith("#"):
            result.append(("heading", line.lstrip("# ").strip()))
        elif re.match(r"Table\s*\.?\s*[\dIVX]+\s*[:.|]", line):
            result.append(("caption", line))
        else:
            result.append(("text", line))
    if table:
        result.append(("table", "\n".join(table)))
    return result


def attach_captions(items: list) -> list:
    """표 제목을 표에 붙입니다. 제목이 표 앞인지 뒤인지는 논문마다 달라 문서별로 판단합니다."""
    kinds = [k for k, _ in items]
    before = after = 0
    for i, kind in enumerate(kinds):
        if kind in ("table", "caption") and (i == 0 or kinds[i - 1] not in ("table", "caption")):
            run = []
            while i < len(kinds) and kinds[i] in ("table", "caption"):
                run.append(kinds[i])
                i += 1
            if len(run) > 1 and len(set(run)) == 2:
                before += run[0] == "caption"
                after += run[0] == "table"
    step = 1 if before > after else -1  # 제목에서 표가 있는 방향

    owner = {}
    for i, kind in enumerate(kinds):
        if kind != "caption":
            continue
        for j in (i + step, i - step):
            if 0 <= j < len(items) and kinds[j] == "table" and j not in owner:
                owner[j] = i
                break
    used = set(owner.values())
    merged = []
    for i, (kind, content) in enumerate(items):
        if i in used:
            continue
        if i in owner:
            content = items[owner[i]][1] + "\n" + content
        merged.append(("text" if kind == "caption" else kind, content))
    return merged

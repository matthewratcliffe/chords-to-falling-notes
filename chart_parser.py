"""Parse a chords-over-lyrics PDF into sections of chord lines."""
import re, sys, json
import pymupdf

BAD = chr(65533)  # replacement char the PDF uses for arrows/separators
CHORD_RE = re.compile(r"^([A-G][#b]?)((?:maj|min|m|M|dim|aug|sus|add|\d)*[0-9]*(?:sus[24]?|add\d+|[#b]\d+)*)?(?:/([A-G][#b]?))?$")
HEADER_RE = re.compile(r"^(intro|verse|pre-?chorus|chorus|bridge|interlude|outro|tag|instrumental|turnaround|repeat)(?![a-z])", re.I)
NONASCII = re.compile(r"[^\x00-\x7f]")


def is_chord(tok):
    return bool(CHORD_RE.match(tok))


def column_lines(page, split_x):
    cols = {0: {}, 1: {}}
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if not s["text"].strip():
                    continue
                col = 0 if s["bbox"][0] < split_x else 1
                y = round(s["bbox"][1])
                cols[col].setdefault(y, []).append((s["bbox"][0], s["text"], "Bold" in s["font"]))
    return {c: [{"y": y, "spans": sorted(v)} for y, v in sorted(d.items())] for c, d in cols.items()}


def classify(line):
    text = NONASCII.sub(" ", "".join(t for _, t, _ in line["spans"])).strip()
    clean = text.replace("-", " ").replace("|", " ")
    toks = clean.split()
    if HEADER_RE.match(text) and not all(is_chord(t) for t in toks):
        return "header", text
    if toks and all(is_chord(t) for t in toks):
        return "chords", text
    return "lyric", text


def parse(path, split_x=310):
    doc = pymupdf.open(path)
    items = []
    for page in doc:
        cols = column_lines(page, split_x)
        for c in (0, 1):
            for ln in cols[c]:
                kind, text = classify(ln)
                items.append({"kind": kind, "text": text, "x": ln["spans"][0][0], "y": ln["y"]})
    return items


def to_sections(items):
    sections, cur = [], None
    for it in items:
        k = it["kind"]
        if k == "header":
            m = re.match(r"^([A-Za-z]+ ?[0-9]*)\s*(?::\s*(.*))?$", it["text"])
            name = (m.group(1) if m else it["text"]).strip()
            cur = {"name": name, "lines": []}
            sections.append(cur)
            rest = m.group(2) if m else None
            if rest:
                cur["lines"].append({"chords": rest.replace(BAD, " ").split(), "lyric": ""})
        elif k == "chords":
            if cur is None:
                cur = {"name": "Intro", "lines": []}; sections.append(cur)
            cur["lines"].append({"chords": it["text"].replace(BAD, " ").split(), "lyric": ""})
        elif k == "lyric" and cur and cur["lines"]:
            last = cur["lines"][-1]
            last["lyric"] = (last["lyric"] + " " + it["text"]).strip()
    return sections


if __name__ == "__main__":
    print(json.dumps(to_sections(parse(sys.argv[1])), ensure_ascii=False))

"""Recover (row, column, value) triples from a PDF page and render them as labelled cells.

The gate's table questions fail for a measured reason: `None BM25 59.1 66.9 55.0 70.9 68.8`
is ten undelimited floats with two header levels above them, and a 3B model splits it by a
column order it invents (`68.8`, which is TREC). The cell-by-cell probe shows the same model
answers correctly when every cell carries its row and column name, and follows the labels even
when they are swapped — so the missing piece is alignment, not comprehension.

PyMuPDF gives word boxes. Words on one baseline are a visual row; numeric tokens are cells;
header tokens above the block are the columns; a header above that, with its tokens sitting
over several columns, is a group label ("Top-20", "Top-100"). Rendering `row · column = value`
is then enough for the model — the probe says so before this module existed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

NUMBER = re.compile(r"^[+-]?\d+(?:[.,]\d+)?%?$")
CAPTION = re.compile(r"^Table\s+(\d+)\s*:", re.IGNORECASE)
LABEL = re.compile(r"^[A-Za-z(#][A-Za-z0-9&+\-.:()/]{0,17}$")
STOP = {"with", "a", "of", "using", "and", "the", "to", "in", "for", "is", "are", "on",
        "by", "as", "that", "this", "from", "we", "our", "was", "were"}
ROW_TOLERANCE = 6.0       # points; a training-scheme label sits ~5 pt off its row baseline
COLUMN_TOLERANCE = 28.0   # points; a cell may sit a few points off its header centre
MAX_GAP = 30.0            # a gap wider than this between header centres starts a new group


@dataclass
class Row:
    label: str
    cells: dict[str, str] = field(default_factory=dict)


@dataclass
class Table:
    page: int
    caption: str
    columns: list[str]
    rows: list[Row]

    def render(self, question: str, max_cells: int = 12) -> str:
        """Only the cells whose row and column are named in the question."""
        q = question.lower()
        asked, captioned = _split_of(q), _split_of(self.caption)
        if asked and captioned and not asked & captioned:
            return ""      # the question asks for the test split, this table is the dev split
        words = _expand(set(re.findall(r"[a-z0-9]+", q)))
        wants_top20 = "top-20" in q or "top 20" in q
        wants_top100 = "top-100" in q or "top 100" in q
        scored = []
        for index, row in enumerate(self.rows):
            label_words = _expand(set(re.findall(r"[a-z0-9]+", row.label.lower())))
            label_overlap = len(words & label_words)
            if label_overlap == 0:
                continue
            combined = "+" in row.label or "&" in row.label
            if combined and "combined" not in q and "+" not in q:
                continue              # "BM25 + DPR" is a third system, not either one asked for
            for column, value in row.cells.items():
                col_words = _expand(set(re.findall(r"[a-z0-9]+", column.lower())))
                col_words -= {"top", "20", "100", "top20", "top100", "top-20", "top-100"}
                if wants_top20 and "top-20" not in column.lower():
                    continue
                if wants_top100 and "top-100" not in column.lower():
                    continue
                col_overlap = len(words & col_words)
                scored.append((label_overlap, col_overlap, -index, row.label, column, value))
        if not scored:
            return ""
        named = [s for s in scored if s[1] > 0]
        if named:
            scored = named          # the question named a dataset, so only that dataset's columns
        scored.sort(reverse=True)
        unit = _unit_of(self.caption)
        cells, seen, per_row = [], set(), {}
        for _lo, _co, _idx, label, column, value in scored:
            key = (label, column.replace("Top-100", "Top-20"))
            if key in seen or per_row.get(label, 0) >= 2:
                continue
            seen.add(key)
            per_row[label] = per_row.get(label, 0) + 1
            cells.append(f"  {label} · {column} = {value}{unit}")
            if len(cells) >= max_cells:
                break
        head = f"[{self.caption or 'table'} — labelled cells, row · column = value]"
        return head + "\n" + "\n".join(cells)


def _unit_of(caption: str) -> str:
    """Cells are bare digits, but a percentage table means percent.

    Only the caption can say so, so only a caption that talks about accuracy or percentages
    gets the sign attached; a table of counts or seconds is left as printed.
    """
    lowered = caption.lower()
    if "%" in caption or "percent" in lowered or "accuracy" in lowered:
        return "%"
    return ""


def _split_of(text: str) -> set[str]:
    """Which data split a question or a caption names, if it names one at all.

    `test` and `dev` are alternatives, not variants: a table measured on the development set
    cannot answer a question that asks for the test numbers, however well its cells line up.
    """
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    found = set()
    for name, split in (("test", "test"), ("dev", "dev"), ("devset", "dev"),
                        ("development", "dev"), ("valid", "valid"),
                        ("validation", "valid"), ("train", "train"),
                        ("training", "train")):
        if name in words:
            found.add(split)
    return found


def _words(path: Path, page: int):
    import pymupdf  # imported lazily: the gate also runs without it

    doc = pymupdf.open(path)
    try:
        return doc[page - 1].get_text("words")
    finally:
        doc.close()


def _rows(words) -> list[list[tuple[float, float, float, str]]]:
    """Group words into visual rows: same baseline, ordered left to right."""
    rows: list[list[tuple[float, float, float, str]]] = []
    for x0, y0, x1, _y1, text, *_ in sorted(words, key=lambda w: (w[1], w[0])):
        if rows and abs(y0 - rows[-1][0][1]) <= ROW_TOLERANCE:
            rows[-1].append((x0, y0, x1, text))
        else:
            rows.append([(x0, y0, x1, text)])
    return rows


def _is_number(text: str) -> bool:
    return bool(NUMBER.match(text.strip()))


def _center(token: tuple[float, float, float, str]) -> float:
    return (token[0] + token[2]) / 2.0


def _usable_header(row: list[tuple[float, float, float, str]]) -> bool:
    if len(row) < 3:
        return False
    for _x0, _y0, _x1, text in row:
        if not LABEL.match(text) or text.lower() in STOP:
            return False
    return True


def extract(path: Path | str, page: int) -> list[Table]:
    """Every table on one page, with its columns named by the header above the data."""
    path = Path(path)
    if not path.exists():
        return []
    words = _words(path, page)
    if not words:
        return []
    rows = _rows(words)
    captions = _caption_positions(words)

    tables: list[Table] = []
    i = 0
    while i < len(rows):
        numbers = [t for t in rows[i] if _is_number(t[3])]
        if len(numbers) < 2:
            i += 1
            continue
        header_row = None
        super_row = None
        for back in range(i - 1, max(-1, i - 10), -1):
            candidate = rows[back]
            if any(_is_number(t[3]) for t in candidate):
                continue
            if _usable_header(candidate):
                header_row = candidate
                if back >= 1 and not any(_is_number(t[3]) for t in rows[back - 1]) \
                        and abs(rows[back - 1][0][1] - candidate[0][1]) <= 3 * ROW_TOLERANCE:
                    super_row = rows[back - 1]
                break
        if header_row is None:
            i += 1
            continue

        clusters: list[list[tuple[float, str]]] = []
        for center, text in sorted((_center(t), t[3]) for t in header_row):
            if clusters and center - clusters[-1][-1][0] <= MAX_GAP:
                clusters[-1].append((center, text))
            else:
                clusters.append([(center, text)])

        labels: list[tuple[float, str]] = []
        for group_tokens in (super_row or [],):
            for x0, _y0, x1, text in group_tokens:
                labels.append(((x0 + x1) / 2.0, text))

        columns: list[tuple[float, str]] = []
        column_centers = [center for cluster in clusters for center, _text in cluster]
        group_labels = [(center, text) for center, text in labels
                        if center > min(column_centers) - 40.0 and text.lower() not in STOP]
        for center in sorted(column_centers):
            text = next(name for c2, name in ((c, t) for cluster in clusters for c, t in cluster) if c2 == center)
            prefix = ""
            if group_labels:
                nearest = min(group_labels, key=lambda item: abs(item[0] - center))
                prefix = nearest[1]
            columns.append((center, f"{prefix} {text}".strip()))
        if len(columns) < 2:
            i += 1
            continue

        caption = _caption(captions, rows[i][0][1])
        table_rows: list[Row] = []
        scheme = ""
        j = i
        while j < len(rows):
            tokens = rows[j]
            cells: dict[str, str] = {}
            for token in tokens:
                if not _is_number(token[3]):
                    continue
                center = _center(token)
                nearest = min(columns, key=lambda col: abs(col[0] - center))
                if abs(nearest[0] - center) <= COLUMN_TOLERANCE:
                    cells[nearest[1]] = token[3]
            if len(cells) < 2:
                break
            label_tokens = sorted((t for t in tokens if not _is_number(t[3])), key=lambda t: t[0])
            words_in_label = [t[3] for t in label_tokens]
            for word in words_in_label:
                if word in {"Single", "Multi", "None"}:
                    scheme = word
            # A training scheme ("Single", "Multi") is printed once per block and the
            # following row ("BM25 + DPR") inherits it; without that, two rows share one
            # label and the renderer cannot tell 76.6 from 78.0.
            if scheme and not any(word in {"Single", "Multi", "None"} for word in words_in_label):
                words_in_label = [scheme] + words_in_label
            table_rows.append(Row(label=" ".join(words_in_label), cells=cells))
            j += 1
        if len(table_rows) >= 1:
            tables.append(Table(page=page, caption=caption,
                                columns=[name for _, name in columns], rows=table_rows))
        i = max(j, i + 1)
    return tables


def _caption_positions(words) -> list[tuple[float, str]]:
    """Every `Table N: …` line with its y, so the caption can be matched to its data."""
    found: list[tuple[float, str]] = []
    lines: dict[float, list[tuple[float, str]]] = {}
    for x0, y0, _x1, _y1, text, *_ in words:
        key = round(y0, 1)
        lines.setdefault(key, []).append((x0, text))
    for y0, tokens in lines.items():
        line = " ".join(text for _x0, text in sorted(tokens))
        if CAPTION.match(line):
            found.append((y0, line.strip()[:220]))
    return sorted(found)


def _expand(tokens: set[str]) -> set[str]:
    """Column headers are abbreviated ("NQ"); the question spells the dataset out."""
    aliases = {
        "natural": "nq", "questions": "nq", "webquestions": "wq", "curatedtrec": "trec",
        "triviaqa": "triviaqa", "squad": "squad", "news": "news", "podcast": "podcast",
    }
    out = set(tokens)
    for token in tokens:
        if token in aliases:
            out.add(aliases[token])
    return out


def _caption(captions: list[tuple[float, str]], data_y: float) -> str:
    """Captions sit above the table in some papers and below it in others."""
    near = [(abs(y - data_y), cap) for y, cap in captions if abs(y - data_y) <= 300]
    return min(near)[1] if near else ""


@lru_cache(maxsize=128)
def _cached_tables(path_str: str, page: int) -> tuple[Table, ...]:
    return tuple(extract(Path(path_str), page))


def tables_for(path: Path | str, page: int) -> list[Table]:
    return list(_cached_tables(str(Path(path).resolve()), int(page)))








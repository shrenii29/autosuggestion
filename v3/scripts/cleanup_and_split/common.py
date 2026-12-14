"""Shared helpers for the Marathi autosuggest data scripts."""
from __future__ import annotations

import csv
import hashlib
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Table:
    fmt: str                 # 'txt' | 'csv' | 'tsv'
    header: list | None      # None for txt
    rows: list               # list[list[str]]
    text_idx: int            # column index of the sentence text

    def texts(self) -> list:
        return [r[self.text_idx] for r in self.rows]


def read_table(path, text_col: str | None = None) -> Table:
    """Read .txt (one sentence per line) or .csv/.tsv (needs text_col).

    Blank rows are dropped, so row indices are stable as long as every
    script reads files through this function.
    """
    path = Path(path)
    ext = path.suffix.lower().lstrip(".")
    if ext in ("csv", "tsv"):
        if not text_col:
            raise SystemExit(f"{path.name}: --text-col is required for {ext} files")
        delim = "," if ext == "csv" else "\t"
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f, delimiter=delim)
            header = next(reader)
            if text_col not in header:
                raise SystemExit(f"{path.name}: column '{text_col}' not in {header}")
            ti = header.index(text_col)
            rows = [r for r in reader if len(r) > ti and r[ti].strip()]
        return Table(ext, header, rows, ti)
    with open(path, encoding="utf-8-sig") as f:
        rows = [[ln.rstrip("\r\n")] for ln in f if ln.strip()]
    return Table("txt", None, rows, 0)


def write_table(t: Table, path, keep: list | None = None) -> None:
    rows = t.rows if keep is None else [t.rows[i] for i in keep]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if t.fmt == "txt":
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(r[0].replace("\n", " ") + "\n")
    else:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="," if t.fmt == "csv" else "\t")
            w.writerow(t.header)
            w.writerows(rows)


def norm_key(s: str) -> str:
    """Comparison key: NFC, drop punctuation/symbols/format chars (ZWJ, ZWNJ),
    map any Unicode digit to ASCII, collapse whitespace.

    Uses Unicode categories on purpose: Python's \\w does not match
    Devanagari combining marks (matras, virama).
    """
    s = unicodedata.normalize("NFC", s)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
        elif cat[0] in ("L", "M", "N"):
            out.append(ch)
        elif cat == "Zs" or ch in "\t\n\r":
            out.append(" ")
        # P*, S*, C* (incl. Cf) dropped
    return " ".join("".join(out).split())


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)
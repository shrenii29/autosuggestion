#!/usr/bin/env python3
"""Step 1: remove cross-split leakage and report how much there was.

Policy (test is never modified):
  * anything in TRAIN that matches a VAL or TEST sentence is removed from TRAIN
  * anything in VAL that matches a TEST sentence is removed from VAL
  * TEST is copied byte-for-byte

Matching:
  * exact   : identical after norm_key() (NFC, punctuation/symbols/ZWJ dropped)
  * near    : rapidfuzz fuzz.ratio >= --near-threshold on the normalized keys
              (only for sentences with >= --short-chars characters; short
              sentences are compared exact-only, because one-character
              differences in short Marathi lines are often different words)

Usage:
  pip install rapidfuzz numpy
  python 01_crosssplit_dedup.py --train train.txt --val val.txt --test test.txt \
      --out-dir data_step1
  # csv/tsv:  add --text-col text

Outputs in --out-dir: train.<ext>, val.<ext>, test.<ext>, removed_pairs.tsv,
manifest.json (sha256 of inputs/outputs, counts, leakage stats).
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz, process

from v3.scripts.cleanup_and_split.common import norm_key, read_table, sha256_file, write_table


def find_pairs(q_keys, r_keys, thr, short_chars, exact_only, workers):
    """All (q_idx, r_idx, score, kind) where query q matches reference r."""
    pairs = []
    exact_idx = defaultdict(list)
    for j, k in enumerate(r_keys):
        if k:
            exact_idx[k].append(j)
    for i, k in enumerate(q_keys):
        if k and k in exact_idx:
            for j in exact_idx[k]:
                pairs.append((i, j, 100, "exact"))
    if exact_only:
        return pairs

    todo = [i for i, k in enumerate(q_keys) if len(k) >= short_chars]
    ref_ids = [j for j, k in enumerate(r_keys) if len(k) >= short_chars]
    ref_txt = [r_keys[j] for j in ref_ids]
    if not todo or not ref_txt:
        return pairs
    chunk_size = 256
    for s in range(0, len(todo), chunk_size):
        chunk = todo[s:s + chunk_size]
        m = process.cdist([q_keys[i] for i in chunk], ref_txt,
                          scorer=fuzz.ratio, score_cutoff=thr,
                          dtype=np.uint8, workers=workers)
        qi, rj = np.nonzero(m)
        for a, b in zip(qi, rj):
            sc = int(m[a, b])
            if thr <= sc < 100:          # 100 == identical keys == exact, already added
                pairs.append((chunk[a], ref_ids[b], sc, "near"))
    return pairs


def leak_stats(pairs, n_queries):
    ex = {q for q, _, _, k in pairs if k == "exact"}
    nr = {q for q, _, _, k in pairs if k == "near"}
    anyq = ex | nr
    return {
        "queries": n_queries,
        "with_exact_match": len(ex),
        "with_near_match": len(nr - ex),
        "with_any_match": len(anyq),
        "pct_with_any_match": round(100 * len(anyq) / max(n_queries, 1), 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text-col", default=None, help="needed for csv/tsv inputs")
    ap.add_argument("--near-threshold", type=int, default=90,
                    help="rapidfuzz ratio 0-100 (default 90)")
    ap.add_argument("--short-chars", type=int, default=25,
                    help="below this normalized length, exact match only (default 25)")
    ap.add_argument("--exact-only", action="store_true")
    ap.add_argument("--workers", type=int, default=-1, help="-1 = all cores")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"train": a.train, "val": a.val, "test": a.test}
    tabs = {k: read_table(v, a.text_col) for k, v in paths.items()}
    texts = {k: t.texts() for k, t in tabs.items()}
    keys = {k: [norm_key(x) for x in v] for k, v in texts.items()}
    print({k: len(v) for k, v in texts.items()}, "sentences read")

    kw = dict(thr=a.near_threshold, short_chars=a.short_chars,
              exact_only=a.exact_only, workers=a.workers)
    p_val_train = find_pairs(keys["val"], keys["train"], **kw)
    p_test_train = find_pairs(keys["test"], keys["train"], **kw)
    p_test_val = find_pairs(keys["test"], keys["val"], **kw)

    stats = {
        "val_vs_train": leak_stats(p_val_train, len(keys["val"])),
        "test_vs_train": leak_stats(p_test_train, len(keys["test"])),
        "test_vs_val": leak_stats(p_test_val, len(keys["test"])),
    }
    train_remove = {r for _, r, _, _ in p_val_train} | {r for _, r, _, _ in p_test_train}
    val_remove = {r for _, r, _, _ in p_test_val}

    # audit trail
    with open(out / "removed_pairs.tsv", "w", encoding="utf-8") as f:
        f.write("removed_from\tremoved_idx\tremoved_text\tmatched_split\tmatched_idx\t"
                "matched_text\tscore\tkind\n")
        for removed_from, ref_split, q_split, pairs in (
            ("train", "train", "val", p_val_train),
            ("train", "train", "test", p_test_train),
            ("val", "val", "test", p_test_val),
        ):
            for q, r, sc, kind in pairs:
                f.write(f"{removed_from}\t{r}\t{texts[ref_split][r]}\t{q_split}\t{q}\t"
                        f"{texts[q_split][q]}\t{sc}\t{kind}\n")

    keep_train = [i for i in range(len(keys["train"])) if i not in train_remove]
    keep_val = [i for i in range(len(keys["val"])) if i not in val_remove]
    names = {}
    for split, keep in (("train", keep_train), ("val", keep_val)):
        names[split] = out / f"{split}.{tabs[split].fmt}"
        write_table(tabs[split], names[split], keep)
    names["test"] = out / f"test.{tabs['test'].fmt}"
    shutil.copyfile(a.test, names["test"])          # byte-for-byte

    manifest = {
        "params": {"near_threshold": a.near_threshold, "short_chars": a.short_chars,
                   "exact_only": a.exact_only},
        "counts": {
            "train": {"before": len(keys["train"]), "after": len(keep_train),
                      "removed": len(train_remove)},
            "val": {"before": len(keys["val"]), "after": len(keep_val),
                    "removed": len(val_remove)},
            "test": {"before": len(keys["test"]), "after": len(keys["test"]), "removed": 0},
        },
        "leakage_before_removal": stats,
        "input_sha256": {k: sha256_file(v) for k, v in paths.items()},
        "output_sha256": {k: sha256_file(v) for k, v in names.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest["counts"], indent=2))
    print(json.dumps(stats, indent=2))
    print(f"\nInspect {out/'removed_pairs.tsv'} (sort by score, read the near matches).")
    print("Test copied unchanged. Do NOT freeze/hash it yet: step 2 may still remove "
          "offensive sentences from all splits.")


if __name__ == "__main__":
    main()
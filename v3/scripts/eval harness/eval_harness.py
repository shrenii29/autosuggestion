#!/usr/bin/env python3
"""Step 3: evaluation harness for next-word suggestion.

FROZEN RULES (do not change between runs, or numbers stop being comparable)
  * A sentence is norm_key()'d (NFC, punctuation/ZWJ dropped) and split on spaces.
  * Every word from the 2nd onward is one evaluation point; the predictor sees
    only the words before it.
  * Hit@k: target word is among the predictor's top-k words.
  * conf = probability the predictor assigns to its top-1 word. A suggestion is
    "shown" only if conf >= tau. tau is chosen on DEV to reach a target coverage
    (30/50/70% of positions) and then reused unchanged on TEST.
  * KSR (keystroke saving rate): typing a word costs len(word)+1 keystrokes
    (chars + space). If suggestions are shown and the word is in the top 3, the
    cost is 1. KSR = 1 - cost_with / cost_without over ALL words (first words of
    sentences are never predicted). Code points approximate keystrokes.
  * 95% CIs: bootstrap over SENTENCES (words of one sentence are correlated).

Commands
  run      evaluate one predictor on a file, write report + per-point results
  compare  paired bootstrap between two `run` outputs (is B really better than A?)
  selftest check the metric code against hand-computed numbers

DEV first (calibrates and saves thresholds), TEST last and only once:
  python 03_eval_harness.py run --train train.txt --data val.txt  --predictor ngram \
        --name ngram_dev  --thresholds-out eval_out/thr_ngram.json
  python 03_eval_harness.py run --train train.txt --data test.txt --predictor ngram \
        --name ngram_test --thresholds-in  eval_out/thr_ngram.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from v3.scripts.cleanup_and_split.common import norm_key, read_table, sha256_file
from predictors import make_predictor

COVS = ("0.3", "0.5", "0.7")
RANK_K = 10
KS = (1, 2, 3)


def words_of(text):
    return norm_key(text).split()


def load_sentences(path, text_col):
    return [words_of(t) for t in read_table(path, text_col).texts()]


# --------------------------------------------------------------------------
# data container + metrics
# --------------------------------------------------------------------------
class D:
    def __init__(self, sent, pos, rank, conf, wlen, tcount, slen, base):
        self.sent = np.asarray(sent, dtype=np.int64)
        self.pos = np.asarray(pos, dtype=np.int64)
        self.rank = np.asarray(rank, dtype=np.int64)
        self.conf = np.asarray(conf, dtype=float)
        self.wlen = np.asarray(wlen, dtype=float)
        self.tcount = np.asarray(tcount, dtype=np.int64)
        self.slen = np.asarray(slen, dtype=np.int64)
        self.base = np.asarray(base, dtype=float)       # per sentence
        r = self.rank
        self.hit = {k: ((r >= 1) & (r <= k)).astype(float) for k in KS}
        self.rr3 = np.where((r >= 1) & (r <= 3), 1.0 / np.maximum(r, 1), 0.0)

    @property
    def n_sent(self):
        return len(self.base)


def compute(d: D, w_pt, w_sent, taus):
    """Weighted metrics (weights = bootstrap sentence counts; all ones = point estimate)."""
    W = w_pt.sum()
    out = {f"hit@{k}": (w_pt * d.hit[k]).sum() / W for k in KS}
    out["mrr@3"] = (w_pt * d.rr3).sum() / W
    base = (w_sent * d.base).sum()
    out["ksr@all"] = (w_pt * d.hit[3] * d.wlen).sum() / base
    for c, tau in taus.items():
        shown = (d.conf >= tau).astype(float)
        sw = (w_pt * shown).sum()
        out[f"cov@{c}"] = sw / W
        out[f"prec1@{c}"] = (w_pt * shown * d.hit[1]).sum() / sw if sw > 0 else np.nan
        out[f"prec3@{c}"] = (w_pt * shown * d.hit[3]).sum() / sw if sw > 0 else np.nan
        out[f"ksr@{c}"] = (w_pt * shown * d.hit[3] * d.wlen).sum() / base
    return out


def bootstrap(d: D, taus, B, seed, keys=None):
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, d.n_sent, d.n_sent), minlength=d.n_sent).astype(float)
        reps.append(compute(d, cnt[d.sent], cnt, taus))
    out = {}
    for k in (keys or reps[0].keys()):
        v = np.array([r[k] for r in reps], dtype=float)
        out[k] = (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return out, reps


def ece(d: D, bins=10):
    correct = d.hit[1]
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(d.conf, edges) - 1, 0, bins - 1)
    rows, e = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        acc, cf = correct[m].mean(), d.conf[m].mean()
        e += m.mean() * abs(acc - cf)
        rows.append((edges[b], edges[b + 1], int(m.sum()), cf, acc))
    return e, rows


# --------------------------------------------------------------------------
# building points
# --------------------------------------------------------------------------
def build_points(sents, predictor, train_counts):
    sent, pos, rank, conf, wlen, tcount, slen, base = [], [], [], [], [], [], [], []
    n_done = 0
    lat = []
    for si, ws in enumerate(sents):
        base.append(sum(len(w) + 1 for w in ws))
        for p in range(1, len(ws)):
            t0 = time.perf_counter()
            cands = predictor.predict(ws[:p])
            lat.append((time.perf_counter() - t0) * 1000)
            top = [w for w, _ in cands[:RANK_K]]
            tgt = ws[p]
            sent.append(si)
            pos.append(p)
            rank.append(top.index(tgt) + 1 if tgt in top else 0)
            conf.append(float(cands[0][1]) if cands else 0.0)
            wlen.append(len(tgt))
            tcount.append(train_counts.get(tgt, 0))
            slen.append(len(ws))
            n_done += 1
            if n_done % 10000 == 0:
                print(f"  {n_done} points...", flush=True)
    return D(sent, pos, rank, conf, wlen, tcount, slen, base), lat


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def fmt(x, pct=True):
    return "nan" if x != x else (f"{100 * x:5.1f}%" if pct else f"{x:.4f}")


def print_report(name, d, point, cis, taus):
    print(f"\n=== {name}: {d.n_sent} sentences, {len(d.rank)} evaluation points ===")
    print("(95% CI = bootstrap over sentences)\n")
    for k in ("hit@1", "hit@2", "hit@3", "mrr@3", "ksr@all"):
        lo, hi = cis[k]
        p = k.startswith(("hit", "ksr"))
        print(f"  {k:9s} {fmt(point[k], p)}   [{fmt(lo, p)} - {fmt(hi, p)}]")
    print("\n  at fixed coverage (tau from dev):")
    print(f"  {'target':>6} {'tau':>8} {'coverage':>9} {'prec@1':>8} {'prec@3':>8} {'KSR':>7}   prec@3 CI")
    for c in COVS:
        lo, hi = cis[f"prec3@{c}"]
        print(f"  {c:>6} {taus[c]:8.4f} {fmt(point[f'cov@{c}']):>9} "
              f"{fmt(point[f'prec1@{c}']):>8} {fmt(point[f'prec3@{c}']):>8} "
              f"{fmt(point[f'ksr@{c}']):>7}   [{fmt(lo)} - {fmt(hi)}]")
    e, rows = ece(d)
    print(f"\n  calibration: ECE = {e:.4f} (0 = confidence matches top-1 accuracy)")
    print("   conf bin      n   mean conf   top-1 acc")
    for lo, hi, n, cf, acc in rows:
        print(f"   {lo:.1f}-{hi:.1f} {n:8d}   {cf:8.3f}   {acc:8.3f}")

    def slices(title, labels, assign):
        print(f"\n  by {title}:   n    hit@1   hit@3")
        for lab, m in zip(labels, assign):
            if m.sum() == 0:
                continue
            print(f"   {lab:>10s} {int(m.sum()):6d}  {fmt(d.hit[1][m].mean())} {fmt(d.hit[3][m].mean())}")

    p = d.pos
    slices("position of target word", ["2nd", "3rd-4th", "5th-7th", "8th+"],
           [p == 1, (p >= 2) & (p <= 3), (p >= 4) & (p <= 6), p >= 7])
    s = d.slen
    slices("sentence length (words)", ["<=4", "5-8", "9-14", "15+"],
           [s <= 4, (s >= 5) & (s <= 8), (s >= 9) & (s <= 14), s >= 15])
    t = d.tcount
    slices("target freq in train", ["unseen", "1-9", "10-99", "100+"],
           [t == 0, (t >= 1) & (t <= 9), (t >= 10) & (t <= 99), t >= 100])


def d_to_json(d: D):
    return {"sent": d.sent.tolist(), "pos": d.pos.tolist(), "rank": d.rank.tolist(),
            "conf": d.conf.tolist(), "wlen": d.wlen.tolist(), "tcount": d.tcount.tolist(),
            "slen": d.slen.tolist(), "base": d.base.tolist()}


def d_from_json(j):
    return D(j["sent"], j["pos"], j["rank"], j["conf"], j["wlen"], j["tcount"], j["slen"], j["base"])


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_run(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = load_sentences(a.train, a.text_col)
    ev = load_sentences(a.data, a.text_col)
    if a.max_sentences and len(ev) > a.max_sentences:
        keep = sorted(random.Random(a.seed).sample(range(len(ev)), a.max_sentences))
        ev = [ev[i] for i in keep]
        print(f"subsampled to {len(ev)} sentences (seed {a.seed})")
    pred = make_predictor(a.predictor, model=a.model, adapter=a.adapter, prepend=a.prepend,
                          beam=a.beam, max_depth=a.max_depth, max_vocab=a.max_vocab,
                          min_count=a.min_count, fp16=a.fp16, device=a.device)
    pred.fit(train)
    tc = Counter(w for s in train for w in s)
    print(f"predictor={a.predictor} train_sentences={len(train)} eval_sentences={len(ev)}")
    d, lat = build_points(ev, pred, tc)
    if len(d.rank) == 0:
        raise SystemExit("no evaluation points (need sentences with >= 2 words)")

    if a.thresholds_in:
        raw = json.load(open(a.thresholds_in))
        taus = {c: float(raw[c]) for c in COVS}
        print(f"thresholds loaded from {a.thresholds_in}")
    else:
        taus = {c: float(np.quantile(d.conf, 1 - float(c))) for c in COVS}
        if not a.thresholds_out:
            print("WARNING: thresholds calibrated on THIS data. Fine for dev only; "
                  "for test use --thresholds-in from the dev run.")
    if a.thresholds_out:
        Path(a.thresholds_out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(taus, open(a.thresholds_out, "w"), indent=2)
        print(f"thresholds saved to {a.thresholds_out}")

    ones_p, ones_s = np.ones(len(d.rank)), np.ones(d.n_sent)
    point = compute(d, ones_p, ones_s, taus)
    cis, _ = bootstrap(d, taus, a.boot, a.seed)
    print_report(a.name, d, point, cis, taus)
    need = a.min_count if a.predictor == "gpt" else 1
    reach = float((d.tcount >= need).mean())
    print(f"\n  ceiling: only {100*reach:.1f}% of target words appear >= {need}x in --train, "
          f"so no predictor using that vocabulary can exceed {100*reach:.1f}% Hit@k.\n"
          f"  Use the SAME --train for every model you compare.")
    lat_s = {"mean": float(np.mean(lat)), "p50": float(np.percentile(lat, 50)),
             "p95": float(np.percentile(lat, 95))}
    print(f"\n  evaluation speed per prediction (ms, this machine, NOT deployment latency): "
          f"mean {lat_s['mean']:.1f}  p50 {lat_s['p50']:.1f}  p95 {lat_s['p95']:.1f}")

    meta = {"name": a.name, "predictor": a.predictor, "data": str(a.data),
            "data_sha256": sha256_file(a.data), "train": str(a.train),
            "train_sha256": sha256_file(a.train), "n_sentences": d.n_sent,
            "n_points": int(len(d.rank)), "bootstrap": a.boot, "seed": a.seed,
            "latency_ms": lat_s,
            "model": a.model, "adapter": a.adapter, "prepend": a.prepend,
            "beam": a.beam, "max_depth": a.max_depth}
    (out / f"{a.name}.report.json").write_text(json.dumps(
        {"meta": meta, "taus": taus, "point": point,
         "ci95": {k: list(v) for k, v in cis.items()}}, indent=2), encoding="utf-8")
    (out / f"{a.name}.points.json").write_text(json.dumps(
        {"meta": meta, "taus": taus, "data": d_to_json(d)}), encoding="utf-8")
    print(f"\nsaved {out/(a.name+'.report.json')} and {out/(a.name+'.points.json')}")


def cmd_compare(a):
    A, B = (json.load(open(p)) for p in (a.a, a.b))
    dA, dB = d_from_json(A["data"]), d_from_json(B["data"])
    if not (np.array_equal(dA.sent, dB.sent) and np.array_equal(dA.pos, dB.pos)):
        raise SystemExit("the two runs do not use the same evaluation points "
                         "(same data file, same --max-sentences/--seed required)")
    keys = ["hit@1", "hit@3", "mrr@3", "ksr@all"] + [f"prec3@{c}" for c in COVS]
    rng = np.random.default_rng(a.seed)
    diffs = {k: [] for k in keys}
    for _ in range(a.boot):
        cnt = np.bincount(rng.integers(0, dA.n_sent, dA.n_sent), minlength=dA.n_sent).astype(float)
        mA = compute(dA, cnt[dA.sent], cnt, A["taus"])
        mB = compute(dB, cnt[dB.sent], cnt, B["taus"])
        for k in keys:
            diffs[k].append(mB[k] - mA[k])
    pA = compute(dA, np.ones(len(dA.rank)), np.ones(dA.n_sent), A["taus"])
    pB = compute(dB, np.ones(len(dB.rank)), np.ones(dB.n_sent), B["taus"])
    print(f"\nA = {A['meta']['name']}   B = {B['meta']['name']}   (difference = B - A, "
          f"paired bootstrap over sentences, {a.boot} resamples)\n")
    print(f"  {'metric':12s} {'A':>8} {'B':>8} {'B-A':>8}   95% CI of B-A   verdict")
    for k in keys:
        v = np.array(diffs[k], dtype=float)
        lo, hi = np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)
        verdict = "B better" if lo > 0 else "A better" if hi < 0 else "no clear difference"
        if k == "mrr@3":      # a 0-1 score, not a percentage
            print(f"  {k:12s} {pA[k]:8.4f} {pB[k]:8.4f} {pB[k]-pA[k]:+8.4f}   "
                  f"[{lo:+.4f}, {hi:+.4f}]   {verdict}")
        else:
            print(f"  {k:12s} {fmt(pA[k]):>8} {fmt(pB[k]):>8} {100*(pB[k]-pA[k]):+7.1f}p   "
                  f"[{100*lo:+.1f}, {100*hi:+.1f}]   {verdict}")


def cmd_selftest(_a=None):
    rank = [1, 2, 0, 3]
    conf = [0.9, 0.6, 0.2, 0.5]
    d = D([0, 0, 1, 1], [1, 2, 1, 2], rank, conf, [3, 4, 5, 2], [0] * 4, [3, 3, 3, 3], [10, 12])
    taus = {"0.5": float(np.quantile(d.conf, 0.5))}
    m = compute(d, np.ones(4), np.ones(2), taus)
    expect = {"hit@1": 0.25, "hit@2": 0.5, "hit@3": 0.75, "mrr@3": (1 + 0.5 + 0 + 1 / 3) / 4,
              "ksr@all": 9 / 22, "cov@0.5": 0.5, "prec1@0.5": 0.5, "prec3@0.5": 1.0,
              "ksr@0.5": 7 / 22}
    bad = [(k, m[k], v) for k, v in expect.items() if abs(m[k] - v) > 1e-9]
    if bad:
        raise SystemExit(f"SELFTEST FAILED: {bad}")
    print("selftest passed: metric math matches hand-computed values")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--train", required=True)
    p.add_argument("--data", required=True, help="file to evaluate on (val for dev, test at the end)")
    p.add_argument("--predictor", default="ngram", help="freq | ngram")
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", default="eval_out")
    p.add_argument("--text-col", default=None)
    p.add_argument("--thresholds-in")
    p.add_argument("--thresholds-out")
    p.add_argument("--max-sentences", type=int, default=None)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=13)
    g = p.add_argument_group("only for --predictor gpt")
    g.add_argument("--model", default=None, help="hub id or local folder (merged model)")
    g.add_argument("--adapter", default=None, help="LoRA adapter folder (needs peft)")
    g.add_argument("--prepend", default="", help='start token used in fine-tuning, e.g. "<|endoftext|>"')
    g.add_argument("--beam", type=int, default=24)
    g.add_argument("--max-depth", type=int, default=5)
    g.add_argument("--max-vocab", type=int, default=50000)
    g.add_argument("--min-count", type=int, default=2)
    g.add_argument("--fp16", action="store_true")
    g.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True, help="A.points.json")
    p.add_argument("--b", required=True, help="B.points.json")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
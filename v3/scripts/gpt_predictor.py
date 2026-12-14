"""Word-level next-word predictor on top of a subword causal LM (e.g. marathi-gpt).

Why this is not just `generate()`:
  An LM predicts subword TOKENS. We need ranked WORDS with real probabilities.

How it works
  1. Candidate words = frequent training words (a vocabulary, see fit()).
  2. Each candidate is tokenized as " " + word and stored in a trie of token ids.
  3. For a prefix, we run the LM and walk the trie with a small beam. The
     probability of a word is
         P(token_1) * P(token_2 | ...) * ... * P(word ends here | all its tokens)
     The last factor ("boundary mass") is the probability that the NEXT token
     starts a new word (or is punctuation / end-of-text). Without it a short
     word like "का" would always outrank a longer word "काम" that begins with
     the same token (a prefix path can never be less likely than its extension).
  4. Words are ranked by this probability; the top one's probability is the
     confidence used for coverage thresholds.

Known approximations (stated, not hidden)
  * Only the canonical tokenization of each word is counted, so true word
    probabilities are slightly under-estimated.
  * The beam can miss a word whose first token is outside the top `beam`
    tokens. Raise `beam` (slower) to check this.
  * No KV cache: this is for EVALUATION, not a latency-optimized engine.
  * `prepend` (e.g. "<|endoftext|>") must match what was used in fine-tuning.

The search core is pure numpy and talks to the model through a small backend
object, so it can be tested without a model (see test_gpt_predictor.py).
"""
from __future__ import annotations

import random
import json
import os
import unicodedata
from collections import Counter

import numpy as np


class _Node:
    __slots__ = ("children", "words", "child_ids", "child_arr")

    def __init__(self):
        self.children = {}
        self.words = []
        self.child_ids = None
        self.child_arr = None


class GPTPredictor:
    name = "gpt"

    def __init__(self, backend, beam: int = 24, max_depth: int = 5, max_vocab: int = 50000,
                 min_count: int = 2, top: int = 10):
        self.be = backend
        self.beam, self.max_depth = beam, max_depth
        self.max_vocab, self.min_count, self.top_n = max_vocab, min_count, top

    # ---------------------------------------------------------------- fit
    def fit(self, sents):
        counts = Counter(w for s in sents for w in s)
        words = [w for w, c in counts.most_common(self.max_vocab) if c >= self.min_count]
        self.vocab = set(words)
        self.root = _Node()
        too_long = 0
        for w in words:
            ids = self.be.encode(" " + w)
            if not ids:
                continue
            if len(ids) > self.max_depth:
                too_long += 1
                continue
            node = self.root
            for t in ids:
                node = node.children.setdefault(t, _Node())
            node.words.append(w)
        stack = [self.root]
        while stack:
            n = stack.pop()
            n.child_ids = list(n.children.keys())
            n.child_arr = np.array(n.child_ids, dtype=np.int64)
            stack.extend(n.children.values())
        print(f"gpt predictor: {len(words) - too_long} candidate words in trie "
              f"({too_long} dropped for needing > {self.max_depth} tokens)")
        self._bidx = self._build_boundary()
        self._check_tokenization(sents)

    def _build_boundary(self):
        """Token ids that end a word: start a new word (leading space), whitespace,
        pure punctuation/symbols, or end-of-text."""
        idx = []
        for i in range(self.be.vocab_size):
            if i == self.be.eos_id:
                idx.append(i)
                continue
            try:
                s = self.be.decode_token(i)
            except Exception:
                continue
            if not s:
                continue
            body = s.strip()
            if s[0].isspace() or (body and all(unicodedata.category(c)[0] in "PS" for c in body)):
                idx.append(i)
        if not idx:
            raise RuntimeError("no word-boundary tokens found; tokenizer not supported")
        print(f"gpt predictor: {len(idx)} boundary tokens out of {self.be.vocab_size}")
        return np.array(idx, dtype=np.int64)

    def _check_tokenization(self, sents, n=300, tol=0.02, seed=1):
        """encode(prefix + ' ' + w) must equal encode(prefix) + encode(' ' + w)."""
        rng = random.Random(seed)
        pairs = []
        for s in rng.sample(sents, min(len(sents), 2000)):
            if len(s) >= 2:
                p = rng.randrange(1, len(s))
                if s[p] in self.vocab:
                    pairs.append((s[:p], s[p]))
            if len(pairs) >= n:
                break
        bad = []
        for pre, w in pairs:
            a = self.be.encode(" ".join(pre + [w]))
            b = self.be.encode(" ".join(pre)) + self.be.encode(" " + w)
            if a != b:
                bad.append((" ".join(pre), w))
        rate = len(bad) / max(len(pairs), 1)
        print(f"gpt predictor: tokenization consistency check: {len(bad)}/{len(pairs)} mismatches")
        if rate > tol:
            raise RuntimeError(
                f"Tokenizer does not split 'prefix + space + word' the way this predictor assumes "
                f"({rate:.1%} mismatches; examples: {bad[:3]}). Candidate words would be "
                f"tokenized differently from real text, so scores would be wrong. "
                f"Check how the tokenizer marks word starts.")

    # ------------------------------------------------------------ predict
    def _base_ids(self, prefix):
        ids = list(self.be.prepend_ids) + self.be.encode(" ".join(prefix))
        # HARD LIMIT to the last 50 tokens to prevent OOM
        limit = min(50, self.be.max_context - self.max_depth - 1)
        return ids[-limit:] if len(ids) > limit else ids

    def _log_boundary(self, lp):
        v = lp[self._bidx]
        m = v.max()
        return float(m + np.log(np.exp(v - m).sum()))

    def predict(self, prefix):
        base = self._base_ids(prefix)
        frontier = [(0.0, [], self.root)]       # (raw logp, path tokens, trie node)
        results = {}
        for _ in range(self.max_depth + 1):
            if not frontier:
                break
            lps = self.be.next_logprobs([base + path for _, path, _ in frontier])
            nxt = []
            for i, (lp0, path, node) in enumerate(frontier):
                lp = lps[i]
                if node.words:
                    final = lp0 + self._log_boundary(lp)
                    for w in node.words:
                        if final > results.get(w, -np.inf):
                            results[w] = final
                if node.child_ids and len(path) < self.max_depth:
                    vals = lp[node.child_arr]
                    k = min(len(vals), self.beam)
                    sel = np.argpartition(-vals, k - 1)[:k] if len(vals) > k else np.arange(len(vals))
                    for j in sel:
                        t = node.child_ids[j]
                        nxt.append((lp0 + float(vals[j]), path + [t], node.children[t]))
            nxt.sort(key=lambda x: -x[0])
            frontier = nxt[: self.beam]
        ranked = sorted(results.items(), key=lambda x: -x[1])[: self.top_n]
        return [(w, float(np.exp(lp))) for w, lp in ranked]


# ---------------------------------------------------------------------------
# Hugging Face backend (torch/transformers imported lazily)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Hugging Face backend (torch/transformers imported lazily)
# ---------------------------------------------------------------------------
class HFBackend:
    """Backend for a Hugging Face causal LM. `model_id` can be a hub id
    (l3cube-pune/marathi-gpt) or a local folder with a merged fine-tuned model.
    `adapter` (optional) is a LoRA adapter folder; it is merged on load (needs peft).
    """

    def __init__(self, model_id, adapter=None, device=None, fp16=False, prepend=""):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Load tokenizer from the adapter folder if available to get the updated vocab
        tok_path = adapter if adapter else model_id
        self.tok = AutoTokenizer.from_pretrained(tok_path)
        
        dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        
        # 2. CRITICAL FIX: Resize the base model's embeddings BEFORE loading the adapter
        # This expands the shape from 50257 to 50258 to match the checkpoint.
        model.resize_token_embeddings(len(self.tok))
        
        # 3. Load and merge the adapter safely
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
            
        self.model = model.to(self.device).eval()
        cfg = self.model.config
        self.vocab_size = len(self.tok) # Use actual tokenizer length
        self.eos_id = self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.eos_id or 0)
        self.max_context = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", 1024)
        self.prepend_ids = self.tok.encode(prepend, add_special_tokens=False) if prepend else []
        print(f"HF backend: device={self.device} vocab={self.vocab_size} max_context={self.max_context} "
              f"prepend_ids={self.prepend_ids}")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode_token(self, i):
        return self.tok.decode([i], clean_up_tokenization_spaces=False)

    def next_logprobs(self, seqs):
        torch = self.torch
        n, L = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((n, L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((n, L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=ids.to(self.device),
                                attention_mask=mask.to(self.device)).logits
            lp = torch.log_softmax(logits[torch.arange(n, device=self.device), last].float(), dim=-1)
        return lp.cpu().numpy()

import json
import time
from pathlib import Path

def load_sentences(filepath):
    """Loads text and splits by whitespace as required by the guide."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip().split() for line in f if line.strip()]

import time
import torch

def evaluate_predictor(predictor, val_sents, thresholds=[0.3, 0.5, 0.7]):
    """Runs the evaluation loop to calculate Hit@k, Coverage, and Precision."""
    total_positions = 0
    hits = {1: 0, 2: 0, 3: 0}
    
    # Track metrics for different confidence thresholds
    cov_counts = {t: 0 for t in thresholds}
    cov_hits3 = {t: 0 for t in thresholds}
    
    start_time = time.time()
    
    for i, sent in enumerate(val_sents):
        # Skip absurdly long sentences that bypassed data cleaning to prevent OOM
        if len(sent) > 150:
            continue
            
        # Score every word position from word 2 onward
        for j in range(1, len(sent)):
            prefix = sent[:j]
            target = sent[j]
            total_positions += 1
            
            # Get predictions [(word, prob), ...]
            preds = predictor.predict(prefix)
            if not preds:
                continue
                
            top_words = [w for w, p in preds]
            top_prob = preds[0][1] if preds else 0.0
            
            # Calculate overall Hit@k
            if target in top_words[:1]: hits[1] += 1
            if target in top_words[:2]: hits[2] += 1
            if target in top_words[:3]: hits[3] += 1
                
            # Calculate threshold-based coverage and precision
            for t in thresholds:
                if top_prob >= t:
                    cov_counts[t] += 1
                    if target in top_words[:3]:
                        cov_hits3[t] += 1
                        
        if (i + 1) % 100 == 0:
            print(f"Evaluated {i + 1}/{len(val_sents)} sentences...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    
    if total_positions == 0:
        return {"error": "No valid word positions found. Evaluation skipped."}
        
    # Compile the final report
    report = {
        "total_positions": total_positions,
        "eval_time_seconds": round(elapsed, 2),
        "overall": {
            "hit@1": hits[1] / total_positions,
            "hit@2": hits[2] / total_positions,
            "hit@3": hits[3] / total_positions,
        },
        "thresholds": {}
    }
    
    for t in thresholds:
        cov_rate = cov_counts[t] / total_positions if total_positions else 0
        prec3 = cov_hits3[t] / cov_counts[t] if cov_counts[t] else 0
        report["thresholds"][str(t)] = {
            "coverage": cov_rate,
            "precision@3": prec3
        }
        
    return report



if __name__ == "__main__":
    #================================baseline========================================================
    
    # 1. Setup file paths (Update these to match your local dataset paths)
    """train_path = r"C:/Users/Shreni/Desktop/autosuggestion/v3/datasets/clean_checked/train.txt"
    val_path = r"C:/Users/Shreni/Desktop/autosuggestion/v3/datasets/clean_checked/val.txt"
    
    print("Loading datasets...")
    train_sents = load_sentences(train_path)
    val_sents = load_sentences(val_path)
    
    # 2. Initialize the Hugging Face Backend for the base MahaGPT model
    # The guide requires running the zero-shot baseline on the base model first
    print("Initializing HFBackend (MahaGPT)...")
    backend = HFBackend(model_id="l3cube-pune/marathi-gpt", fp16=True)
    
    # 3. Initialize and fit the Predictor
    print("Initializing GPTPredictor...")
    # Reduce beam size to save memory
    predictor = GPTPredictor(backend=backend, beam=12)
    
    # Fit the vocabulary trie using the frequent words from your training set
    print("Fitting predictor on training data...")
    predictor.fit(train_sents)
    
    # 4. Run the evaluation on the validation set
    print(f"Starting evaluation on {len(val_sents)} validation sentences...")
    report = evaluate_predictor(predictor, val_sents)
    
    # 5. Output results
    print("\n=== Phase 2 Zero-Shot Evaluation Report ===")
    print(json.dumps(report, indent=2))"""

    #==================================baseline end======================================

    #==================================lora fine tuned===================================    
    # 1. Setup file paths
    train_path = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\learning_curve\train_100pct.txt"
    val_path = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\val.txt"
    
    # EXACT path to where your training script saved the LoRA weights
    adapter_path = r"C:\Users\Shreni\Desktop\autosuggestion\v3\models\lora_split_100\final_adapter"
    output_log = r"C:\Users\Shreni\Desktop\autosuggestion\v3\models\lora_eval_report_split100.json" #increasing v means increasing epochs, v1 was 2 epochs, v2 is 8
    
    print("Loading datasets...")
    train_sents = load_sentences(train_path)
    val_sents = load_sentences(val_path)[:500]
    
    # 2. Initialize the Hugging Face Backend with the Stage A LoRA adapter
    print(f"Initializing HFBackend (MahaGPT + LoRA from {adapter_path})...")
    backend = HFBackend(
        model_id="l3cube-pune/marathi-gpt", 
        adapter=adapter_path, 
        fp16=True
    )
    
    # 3. Initialize and fit the Predictor
    print("Initializing GPTPredictor...")
    # Kept beam=12 and max_depth limits to prevent the VRAM crashes you saw earlier
    predictor = GPTPredictor(backend=backend, beam=12) 
    
    print("Fitting predictor on training data...")
    predictor.fit(train_sents)
    
    # 4. Run the evaluation on the validation set
    print(f"Starting evaluation on {len(val_sents)} validation sentences...")
    report = evaluate_predictor(predictor, val_sents)
    
    # 5. Output and permanently log results
    print("\n=== Phase 4 Stage A Evaluation Report ===")
    print(json.dumps(report, indent=2))
    
    if "error" not in report:
        with open(output_log, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSuccess! Full evaluation report saved to: {output_log}")
    #=================================lora fine tuned end===================================
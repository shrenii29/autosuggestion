"""Step 3 made simple: edit the lines below, save, run:  python run_step3.py

Order:
  1. MODE="dev",  PREDICTOR="freq"   -> context-free baseline
  2. MODE="dev",  PREDICTOR="ngram"  -> word-trigram baseline
  3. (later) the same for each model you build
  4. MODE="test" ONLY ONCE, at the very end, after you've decided what to report.
     It reuses the thresholds saved by the dev run of the same predictor.
Compare two finished runs:  MODE="compare", COMPARE_A / COMPARE_B = their names.
"""

# ====== EDIT THESE ============================================================
MODE = "dev"                        # "dev", "test" or "compare"
PREDICTOR = "freq"                 # "freq" or "ngram"
TRAIN = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\learning_curve\train_10pct.txt"   # use step1_output/train.txt if step 2 isn't done
DEV = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\val.txt"
TEST = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\test.txt"
TEXT_COL = None                     # only for .csv/.tsv
MAX_SENTENCES = 500               # e.g. 500 for a quick trial run
OUT_DIR = "eval_out_spli10"
COMPARE_A = "freq_test"             # names of two finished runs (for MODE="compare")
COMPARE_B = "ngram_test"
# ==============================================================================

import importlib.util
import sys
from pathlib import Path

here = Path(__file__).parent
sys.path.insert(0, str(here))
spec = importlib.util.spec_from_file_location("harness", here / "eval_harness.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

thr = f"{OUT_DIR}/thresholds_{PREDICTOR}.json"
extra = (["--text-col", TEXT_COL] if TEXT_COL else []) + \
        (["--max-sentences", str(MAX_SENTENCES)] if MAX_SENTENCES else [])

if MODE == "dev":
    args = ["run", "--train", TRAIN, "--data", DEV, "--predictor", PREDICTOR,
            "--name", f"{PREDICTOR}_dev", "--out-dir", OUT_DIR,
            "--thresholds-out", thr, *extra]
elif MODE == "test":
    if not Path(thr).exists():
        raise SystemExit(f"Run MODE='dev' for '{PREDICTOR}' first (needs {thr}).")
    args = ["run", "--train", TRAIN, "--data", TEST, "--predictor", PREDICTOR,
            "--name", f"{PREDICTOR}_test", "--out-dir", OUT_DIR,
            "--thresholds-in", thr, *extra]
elif MODE == "compare":
    args = ["compare", "--a", f"{OUT_DIR}/{COMPARE_A}.points.json",
            "--b", f"{OUT_DIR}/{COMPARE_B}.points.json"]
else:
    raise SystemExit('MODE must be "dev", "test" or "compare"')

harness.main(args)
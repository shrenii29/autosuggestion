"""Step 1 made simple: edit the 3 paths below, save, then run:  python run_step1.py"""

# ====== EDIT THESE THREE LINES (full path to each of your cleaned files) ======
TRAIN = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean\MahaSent_All_Train_Clean.txt"
VAL = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean\MahaSent_All_Val_Clean.txt"
TEST = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean\MahaSent_All_Test_Clean.txt"
# ====== only if your files are .csv or .tsv: put the sentence column name ======
TEXT_COL = None        # e.g. "sentence"
# ====== where results go (a new folder is created) ======
OUT_DIR = "clean_checked"
# ==============================================================================

import importlib.util
import sys
from pathlib import Path

here = Path(__file__).parent
sys.path.insert(0, str(here))
spec = importlib.util.spec_from_file_location("dedup", here / "crosssplit_dedup.py")
dedup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dedup)

args = ["--train", TRAIN, "--val", VAL, "--test", TEST, "--out-dir", OUT_DIR]
if TEXT_COL:
    args += ["--text-col", TEXT_COL]
sys.argv = ["01_crosssplit_dedup.py"] + args
dedup.main()
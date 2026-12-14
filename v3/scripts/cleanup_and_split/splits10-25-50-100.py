# this is to to shuffle ~24k sentences and generate the 10%, 25%, 50%, and 100% data splits and to test them individually
# we will then run train_lora using the same parameters= 8 epochs and 32 rank

import random
import os

def create_learning_curve_splits(train_path, output_dir, seed=42):
    print(f"Loading corpus from: {train_path}")
    with open(train_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    # Deterministic shuffle ensures smaller splits are strict subsets of larger ones
    rng = random.Random(seed)
    rng.shuffle(lines)

    total_lines = len(lines)
    splits = {
        "10": int(total_lines * 0.10),
        "25": int(total_lines * 0.25),
        "50": int(total_lines * 0.50),
        "100": total_lines
    }

    os.makedirs(output_dir, exist_ok=True)

    for pct, count in splits.items():
        split_path = os.path.join(output_dir, f"train_{pct}pct.txt")
        with open(split_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines[:count]) + '\n')
        print(f"Created {pct}% split: {count} sentences saved to {split_path}")

if __name__ == "__main__":
    # Update these paths as needed
    train_path = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\train.txt"
    output_dir = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\learning_curve"
    create_learning_curve_splits(train_path, output_dir)
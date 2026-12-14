import os
import csv
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer, 
    TrainerCallback
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType

# ---------------------------------------------------------------------------
# 1. Custom Logger Callback
# ---------------------------------------------------------------------------
class CSVLogCallback(TrainerCallback):
    """Saves all training and evaluation metrics to a CSV file."""
    def __init__(self, log_filepath):
        self.log_filepath = log_filepath
        # Create file and write headers if it doesn't exist
        if not os.path.exists(self.log_filepath):
            with open(self.log_filepath, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["step", "epoch", "loss", "eval_loss", "learning_rate"])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            with open(self.log_filepath, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    state.global_step,
                    round(state.epoch or 0, 2),
                    logs.get("loss", ""),
                    logs.get("eval_loss", ""),
                    logs.get("learning_rate", "")
                ])

# ---------------------------------------------------------------------------
# 2. Data Packing Function
# ---------------------------------------------------------------------------
def load_and_pack_data(file_path, tokenizer, block_size=512):
    """
    Reads documents, tokenizes them, inserts EOS tokens, and packs them 
    into fixed-size chunks for causal LM training as required by the guide.
    """
    print(f"Reading and tokenizing {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        # Assuming one document/sentence per line; join with EOS token
        raw_text = f.read().replace('\n', tokenizer.eos_token)
        
    tokenized = tokenizer(raw_text, return_tensors=None, add_special_tokens=False)
    input_ids = tokenized['input_ids']
    
    # Pack into chunks of block_size
    packed_input_ids = []
    packed_labels = []
    
    for i in range(0, len(input_ids) - block_size + 1, block_size):
        chunk = input_ids[i : i + block_size]
        packed_input_ids.append(chunk)
        packed_labels.append(chunk) # Causal LM labels are the same as input_ids
        
    return Dataset.from_dict({
        "input_ids": packed_input_ids,
        "labels": packed_labels
    })

# ---------------------------------------------------------------------------
# 3. Main Training Execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # --- Paths ---
    train_path = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\learning_curve\train_100pct.txt"
    val_path = r"C:\Users\Shreni\Desktop\autosuggestion\v3\datasets\clean_checked\val.txt"
    output_dir = r"C:\Users\Shreni\Desktop\autosuggestion\v3\models\lora_split_100"
    log_file = r"C:\Users\Shreni\Desktop\autosuggestion\v3\models\training_logs_split100.csv"
    
    os.makedirs(output_dir, exist_ok=True)

    # --- Setup Model & Tokenizer ---
    # --- Setup Model & Tokenizer ---
    model_id = "l3cube-pune/marathi-gpt"
    print(f"Loading tokenizer and model: {model_id}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # 1. Address the missing special tokens warned about in the guide
    special_tokens_dict = {}
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = "<|endoftext|>" # Standard GPT-2 EOS
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = "<|endoftext|>"
        
    if special_tokens_dict:
        tokenizer.add_special_tokens(special_tokens_dict)

    # 2. Load the model (using 'dtype' instead of 'torch_dtype' to clear the warning)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        dtype=torch.float16, 
        device_map="auto"
    )
    
    # 3. CRITICAL: Resize the model's vocabulary embeddings to account for the newly added EOS/PAD tokens
    # This must happen BEFORE initializing the LoRA adapters
    model.resize_token_embeddings(len(tokenizer))
    
    # --- Data Packing ---
    # Using block_size 512 to save GPU VRAM. You can increase to 1024 if memory permits.
    train_dataset = load_and_pack_data(train_path, tokenizer, block_size=512)
    val_dataset = load_and_pack_data(val_path, tokenizer, block_size=512)
    print(f"Packed {len(train_dataset)} training chunks and {len(val_dataset)} validation chunks.")

    # --- LoRA Configuration ---
    # Heuristics applied: r=32, alpha=2r, targeting attention and MLP layers
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["c_attn", "c_proj", "c_fc"], # GPT-2 specific targets
        fan_in_fan_out=True, # STRICTLY REQUIRED for GPT-2 Conv1D layers
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Training Arguments ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=8,              # 1-3 epochs over large data[cite: 1]
        per_device_train_batch_size=2,   # Micro-batching to prevent OOM
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,   # Effective batch size = 16
        learning_rate=2e-4,              # LR between 1e-4 and 3e-4[cite: 1]
        fp16=True,                       # Mixed precision for VRAM savings
        eval_strategy="steps",
        eval_steps=100,                  # Log train and dev loss every N steps[cite: 1]
        save_strategy="steps",
        save_steps=100,
        logging_steps=20,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    # --- Initialize Trainer ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[CSVLogCallback(log_filepath=log_file)]
    )

    # --- Start Training ---
    print("Starting LoRA fine-tuning...")
    trainer.train()
    
    # Save the final adapter weights
    print(f"Saving final model adapter to {output_dir}/final_adapter...")
    trainer.model.save_pretrained(os.path.join(output_dir, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(output_dir, "final_adapter"))
    print("Training complete! Logs saved to", log_file)
import os
import torch
import torch.nn.functional as F
from typing import List, Dict
import re
import threading
import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

class L3CubeMarathiModelEngine:
    """
    Fine-Tuned L3Cube Marathi Neural Language Model Engine.
    Loads base model 'l3cube-pune/marathi-gpt' and fine-tuned PEFT LoRA adapter
    weights simultaneously to allow live comparative evaluation.
    """
    def __init__(self, model_name: str = "l3cube-pune/marathi-gpt"):
        self.model_name = model_name
        self.tokenizer = None
        self.base_model = None
        self.lora_model = None
        self.is_loaded = False
        self.load_error = None
        # Load HuggingFace + LoRA model in background thread
        thread = threading.Thread(target=self._load_hf_model_thread, daemon=True)
        thread.start()

    def _load_hf_model_thread(self):
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel

            # DYNAMIC PATH: Automatically traverses from backend/ up to v2/models/
            backend_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(backend_dir)
            lora_dir = r"C:\Users\Shreni\Desktop\models\AutoSuggestion\v3\models\lora_stage_A\final_adapter"

            print(f"[*] Expected LoRA path: {lora_dir}")
            print(f"[*] Loading Base Model: {self.model_name}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.base_model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self.base_model.eval()

            if os.path.exists(lora_dir):
                print(f"[*] Loading Fine-Tuned Marathi-GPT LoRA from: {lora_dir}...")
                lora_base = AutoModelForCausalLM.from_pretrained(self.model_name)
                lora_base.resize_token_embeddings(50258)
                self.lora_model = PeftModel.from_pretrained(lora_base, lora_dir).merge_and_unload()
                self.lora_model.eval()
                print("[*] Both Base Model & Fine-Tuned PEFT LoRA Marathi Model ready!")
            else:
                self.lora_model = None
                print(f"[!] ERROR: LoRA not found at {lora_dir}")

            self.is_loaded = True

        except Exception as e:
            import traceback
            self.load_error = f"{type(e).__name__}: {e}"
            print(f"[!] Warning loading model: {self.load_error}")
            traceback.print_exc()
            self.is_loaded = False

    def predict_top_5(self, text_prefix: str, active_word: str = "", model_mode: str = "fine_tuned") -> List[Dict[str, float]]:
        # Preserves trailing space so the model knows to predict the NEXT word
        clean_prefix = text_prefix.lstrip()
        if not clean_prefix.strip() and active_word:
            clean_prefix = active_word

        results = []
        seen = set()

        # Strict routing based on the UI toggle
        if model_mode == "fine_tuned":
            if self.lora_model is None:
                msg = f"[LoRA_ERR: {self.load_error}]" if self.load_error else "[LoRA_LOADING...]"
                return [{"word": msg, "score": 1.0}]
            target_model = self.lora_model
        else:
            if self.base_model is None:
                return [{"word": "[BASE_MISSING]", "score": 1.0}]
            target_model = self.base_model

        # Neural LM inference
        if self.is_loaded and self.tokenizer and clean_prefix:
            try:
                inputs = self.tokenizer(clean_prefix, return_tensors="pt")
                with torch.no_grad():
                    outputs = target_model(**inputs)
                    next_token_logits = outputs.logits[0, -1, :]
                    probs = F.softmax(next_token_logits, dim=-1)
                    
                    top_k = torch.topk(probs, k=35)
                    
                    for score, token_id in zip(top_k.values.tolist(), top_k.indices.tolist()):
                        word = self.tokenizer.decode([token_id]).strip()
                        clean_w = re.sub(r'[^\u0900-\u097F]', '', word)
                        
                        if clean_w and clean_w not in seen and not re.match(r'^[\u0966-\u096F\d]+$', clean_w):
                            seen.add(clean_w)
                            results.append({"word": clean_w, "score": round(score, 3)})
                            if len(results) >= 5:
                                break
            except Exception as ex:
                print(f"[!] Neural inference exception: {ex}")

        return results[:5]

# Global Singleton Instance
model_engine = L3CubeMarathiModelEngine()

if __name__ == "__main__":
    import time
    print("Waiting for L3Cube Models to load...")
    start = time.time()
    while not model_engine.is_loaded and (time.time() - start) < 30.0:
        time.sleep(0.2)
        
    print("\n--- BASE MODEL PREDICTIONS ---")
    res_base = model_engine.predict_top_5("तू आज ", model_mode="base")
    print("Prefix: 'तू आज ' -> Top 5:", [r['word'] for r in res_base])

    print("\n--- FINE-TUNED LORA PREDICTIONS ---")
    res_ft = model_engine.predict_top_5("तू आज ", model_mode="fine_tuned")
    print("Prefix: 'तू आज ' -> Top 5:", [r['word'] for r in res_ft])
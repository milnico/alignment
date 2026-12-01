"""
Regenerate the 108-row LLM/VLM sentence embeddings over the full 108-instruction
set (Missions_ALL.npy), which the committed repo was missing (only 18-row
GO-TO-synonym files existed). See CLAUDE.md section 5.

Extraction protocol (matches the paper, Sec. "Extraction of embeddings"):
  - decoder-only LLMs (LLaMA, Qwen, DeepSeek): mean-pool the last hidden layer
    over real tokens (attention mask). DeepSeek also saved with last-token pooling.
  - BERT: [CLS] token of the last layer.
  - CLIP: text-encoder projected features (get_text_features), 512-dim.
  - BLIP: text-encoder [CLS] of last hidden state, 768-dim.

Checkpoints (confirmed with author 2026-11-16):
  llama    -> unsloth/llama-3-8b-instruct-bnb-4bit   (4-bit, hidden 4096)
  qwen     -> Qwen/Qwen2.5-3B                         (hidden 2048)
  deepseek -> deepseek-ai/deepseek-llm-7b-base        (hidden 4096)
  bert     -> bert-base-uncased                       (hidden 768, [CLS])
  clip     -> openai/clip-vit-base-patch32            (proj 512)
  blip     -> Salesforce/blip-itm-base-coco           (text enc 768, [CLS])

Outputs: <name>_embeddings_108.npy  (float32, shape (108, hidden))
"""
import gc
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MISSIONS = [str(s) for s in np.load("Missions_ALL.npy")]
N = len(MISSIONS)
assert N == 108, f"expected 108 missions, got {N}"
print(f"Loaded {N} instructions. Device={DEVICE}\n")


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save(name, arr):
    arr = np.asarray(arr, dtype=np.float32)
    assert arr.shape[0] == N, f"{name}: expected {N} rows, got {arr.shape}"
    out = f"{name}_embeddings_108.npy"
    np.save(out, arr)
    print(f"  saved {out}  shape={arr.shape}\n")


# ---------------- Decoder-only LLMs: mean-pool (+ last-token for deepseek) -----
def run_decoder(name, model_id, also_last=False, load_4bit=False):
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    print(f"[{name}] loading {model_id} (4bit={load_4bit}) ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = dict(torch_dtype=torch.float16, output_hidden_states=True)
    if load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        kw["device_map"] = {"": 0}
    model = AutoModel.from_pretrained(model_id, **kw)
    if not load_4bit:
        model = model.to(DEVICE)
    model.eval()

    mean_vecs, last_vecs = [], []
    with torch.no_grad():
        for s in MISSIONS:
            enc = tok(s, return_tensors="pt").to(model.device)
            hs = model(**enc).hidden_states[-1][0]           # (T, H)
            mean_vecs.append(hs.mean(0).float().cpu().numpy())
            last_vecs.append(hs[-1].float().cpu().numpy())
    save(name, np.stack(mean_vecs))
    if also_last:
        save(f"{name}_last", np.stack(last_vecs))
    del model, tok
    free()


# ---------------- BERT: [CLS] -------------------------------------------------
def run_bert(model_id="bert-base-uncased"):
    from transformers import AutoModel, AutoTokenizer
    print(f"[bert] loading {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
    vecs = []
    with torch.no_grad():
        for s in MISSIONS:
            enc = tok(s, return_tensors="pt").to(DEVICE)
            cls = model(**enc).last_hidden_state[0, 0]       # [CLS]
            vecs.append(cls.float().cpu().numpy())
    save("bert_base", np.stack(vecs))
    del model, tok
    free()


# ---------------- CLIP: projected text features -------------------------------
def run_clip(model_id="openai/clip-vit-base-patch32"):
    from transformers import CLIPModel, CLIPProcessor
    print(f"[clip] loading {model_id} ...")
    proc = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(DEVICE).eval()
    vecs = []
    with torch.no_grad():
        for s in MISSIONS:
            t = proc(text=[s], return_tensors="pt", padding=True).to(DEVICE)
            f = model.get_text_features(input_ids=t.input_ids,
                                        attention_mask=t.attention_mask)[0]
            vecs.append(f.float().cpu().numpy())
    save("clip", np.stack(vecs))
    del model, proc
    free()


# ---------------- BLIP: text-encoder [CLS] ------------------------------------
def run_blip(model_id="Salesforce/blip-itm-base-coco"):
    from transformers import BlipForImageTextRetrieval, AutoProcessor
    print(f"[blip] loading {model_id} ...")
    proc = AutoProcessor.from_pretrained(model_id)
    model = BlipForImageTextRetrieval.from_pretrained(model_id).to(DEVICE).eval()
    vecs = []
    with torch.no_grad():
        for s in MISSIONS:
            t = proc(text=[s], return_tensors="pt", padding=True).to(DEVICE)
            cls = model.text_encoder(input_ids=t.input_ids,
                                     attention_mask=t.attention_mask).last_hidden_state[0, 0]
            vecs.append(cls.float().cpu().numpy())
    save("blip", np.stack(vecs))
    del model, proc
    free()


if __name__ == "__main__":
    run_bert()
    run_clip()
    run_blip()
    run_decoder("qwen", "Qwen/Qwen2.5-3B")
    run_decoder("deepseek", "deepseek-ai/deepseek-llm-7b-base", also_last=True)
    run_decoder("llama", "unsloth/llama-3-8b-instruct-bnb-4bit", load_4bit=True)
    print("ALL DONE.")

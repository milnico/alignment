"""
Extract LLM/VLM embeddings for the two reviewer controls, using the SAME
extraction protocol as generate_embeddings_108.py (same checkpoints/pooling):

  (1) verb-synonym set : Missions_Extended.npy (216 = 6 verbs x 3 obj x 6 col x 2 det)
                         -> <name>_embeddings_216.npy
  (2) paraphrase sets  : paraphrases_108.npy (para1, para2; de-templated 108)
                         -> <name>_para1_embeddings_108.npy, <name>_para2_embeddings_108.npy

Each model is loaded once and used to embed all three sentence lists.
Run (after make_paraphrases.py):
    export PATH="/home/nac/anaconda3/envs/llm_train/bin:$PATH"
    python3 generate_embeddings_controls.py
"""
import gc
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXT216 = [str(s) for s in np.load("Missions_Extended.npy", allow_pickle=True)]
PARA = np.load("paraphrases_108.npy", allow_pickle=True)
PARA1 = [str(s) for s in PARA[0]]
PARA2 = [str(s) for s in PARA[1]]
SETS = {"216": EXT216, "para1": PARA1, "para2": PARA2}
print(f"Device={DEVICE}  | 216={len(EXT216)} para1={len(PARA1)} para2={len(PARA2)}\n")


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save(name, setkey, arr):
    arr = np.asarray(arr, dtype=np.float32)
    out = (f"{name}_embeddings_216.npy" if setkey == "216"
           else f"{name}_{setkey}_embeddings_108.npy")
    np.save(out, arr)
    print(f"  saved {out}  shape={arr.shape}")


# ---------------- Decoder-only LLMs: mean-pool last hidden layer --------------
def run_decoder(name, model_id, load_4bit=False):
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
    with torch.no_grad():
        for setkey, sents in SETS.items():
            vecs = []
            for s in sents:
                enc = tok(s, return_tensors="pt").to(model.device)
                hs = model(**enc).hidden_states[-1][0]
                vecs.append(hs.mean(0).float().cpu().numpy())
            save(name, setkey, np.stack(vecs))
    del model, tok
    free()
    print()


def run_bert(model_id="bert-base-uncased"):
    from transformers import AutoModel, AutoTokenizer
    print(f"[bert] loading {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
    with torch.no_grad():
        for setkey, sents in SETS.items():
            vecs = []
            for s in sents:
                enc = tok(s, return_tensors="pt").to(DEVICE)
                vecs.append(model(**enc).last_hidden_state[0, 0].float().cpu().numpy())
            save("bert_base", setkey, np.stack(vecs))
    del model, tok
    free()
    print()


def run_clip(model_id="openai/clip-vit-base-patch32"):
    from transformers import CLIPModel, CLIPProcessor
    print(f"[clip] loading {model_id} ...")
    proc = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(DEVICE).eval()
    with torch.no_grad():
        for setkey, sents in SETS.items():
            vecs = []
            for s in sents:
                t = proc(text=[s], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
                f = model.get_text_features(input_ids=t.input_ids,
                                            attention_mask=t.attention_mask)[0]
                vecs.append(f.float().cpu().numpy())
            save("clip", setkey, np.stack(vecs))
    del model, proc
    free()
    print()


def run_blip(model_id="Salesforce/blip-itm-base-coco"):
    from transformers import BlipForImageTextRetrieval, AutoProcessor
    print(f"[blip] loading {model_id} ...")
    proc = AutoProcessor.from_pretrained(model_id)
    model = BlipForImageTextRetrieval.from_pretrained(model_id).to(DEVICE).eval()
    with torch.no_grad():
        for setkey, sents in SETS.items():
            vecs = []
            for s in sents:
                t = proc(text=[s], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
                cls = model.text_encoder(input_ids=t.input_ids,
                                         attention_mask=t.attention_mask).last_hidden_state[0, 0]
                vecs.append(cls.float().cpu().numpy())
            save("blip", setkey, np.stack(vecs))
    del model, proc
    free()
    print()


if __name__ == "__main__":
    run_bert()
    run_clip()
    run_blip()
    run_decoder("qwen", "Qwen/Qwen2.5-3B")
    run_decoder("deepseek", "deepseek-ai/deepseek-llm-7b-base")
    run_decoder("llama", "unsloth/llama-3-8b-instruct-bnb-4bit", load_4bit=True)
    print("ALL DONE.")

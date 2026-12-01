"""Embed the two uniform paraphrase sets (lex, tmpl) across all 6 models, same
protocol as generate_embeddings_controls.py. Outputs:
    <name>_lex_embeddings_108.npy, <name>_tmpl_embeddings_108.npy
"""
import numpy as np
import generate_embeddings_controls as g

PU = np.load("paraphrases_uniform_108.npy", allow_pickle=True)
g.SETS = {"lex": [str(s) for s in PU[0]], "tmpl": [str(s) for s in PU[1]]}
print("sets:", {k: len(v) for k, v in g.SETS.items()})

g.run_bert()
g.run_clip()
g.run_blip()
g.run_decoder("qwen", "Qwen/Qwen2.5-3B")
g.run_decoder("deepseek", "deepseek-ai/deepseek-llm-7b-base")
g.run_decoder("llama", "unsloth/llama-3-8b-instruct-bnb-4bit", load_4bit=True)
print("UNIFORM PARAPHRASE EXTRACTION DONE.")

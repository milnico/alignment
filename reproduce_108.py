"""
Reproduce the paper's core alignment results on the full 108-instruction set,
using the regenerated 108-row LLM/VLM embeddings (generate_embeddings_108.py)
and the committed 108-row ALM (EXTENDEDTOKENCUSTOM_ALL_PCA_VEC*.npy).

Produces:
  - Table 3 : mean(std) P@{1,5,10,15} between ALM and each model + RANDOM
  - Fig 3   : P@15 heatmap among all models           -> figures_emb/repro_heatmap_108.png
  - Fig 5   : Procrustes disparity ALM vs each model   -> figures_emb/repro_procrustes_108.png
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial import procrustes
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("figures_emb", exist_ok=True)
rng = np.random.default_rng(0)
N = 108

# ---- ALM replications (committed 108-row files) ------------------------------
alm_files = ["EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy",
             "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_1.npy",
             "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_2.npy",
             "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_3.npy",
             "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_4.npy",
             "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_5.npy"]
alm_reps = [np.squeeze(np.load(f)) for f in alm_files]
assert all(a.shape[0] == N for a in alm_reps)
print(f"ALM replications: {len(alm_reps)}  (shape {alm_reps[0].shape})")

# ---- Regenerated LLM/VLM embeddings (108 rows) -------------------------------
model_files = {
    "Clip":     "clip_embeddings_108.npy",
    "Bert":     "bert_base_embeddings_108.npy",
    "Blip":     "blip_embeddings_108.npy",
    "Qwen":     "qwen_embeddings_108.npy",
    "Llama":    "llama_embeddings_108.npy",
    "DeepSeek": "deepseek_embeddings_108.npy",
}
models = {k: np.squeeze(np.load(v)).astype(np.float64) for k, v in model_files.items()}
for k, v in models.items():
    assert v.shape[0] == N, f"{k}: {v.shape}"
# RANDOM baseline: unit-normalized N(0,1), dim 128 (as in paper)
rnd = rng.standard_normal((N, 128))
models["RANDOM"] = rnd / np.linalg.norm(rnd, axis=1, keepdims=True)


def sim(X):
    return cosine_similarity(X)


def precision_at_k(simA, simB, k):
    """Mean overlap of top-k nearest neighbors (excluding self)."""
    A = simA.copy(); B = simB.copy()
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]
    tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(A.shape[0])])


# ============================ TABLE 3 ========================================
ks = [1, 5, 10, 15]
alm_sims = [sim(a) for a in alm_reps]
order = ["Clip", "Bert", "Blip", "Qwen", "Llama", "DeepSeek", "RANDOM"]
model_sims = {m: sim(models[m]) for m in order}

print("\n==================== TABLE 3  (ALM vs model) ====================")
print(f"{'Model':10s}" + "".join(f"  K={k:<11d}" for k in ks))
table = {}
for m in order:
    row = {}
    for k in ks:
        vals = [precision_at_k(asim, model_sims[m], k) for asim in alm_sims]
        row[k] = (np.mean(vals), np.std(vals))
    table[m] = row
    print(f"{m:10s}" + "".join(f"  {row[k][0]:.2f} ({row[k][1]:.2f})" for k in ks))

paper = {  # paper Table 3, K=15
    "Clip": 0.31, "Bert": 0.35, "Blip": 0.66, "Qwen": 0.68,
    "Llama": 0.70, "DeepSeek": 0.70, "RANDOM": 0.13,
}
print("\nP@15  repro vs paper:")
for m in order:
    print(f"  {m:10s} repro={table[m][15][0]:.2f}   paper={paper[m]:.2f}")

# ============================ FIG 3: heatmap =================================
all_names = ["ALM"] + order
# ALM sim = mean over reps for the heatmap pairwise P@15
P = np.zeros((len(all_names), len(all_names)))
sims_all = {"ALM": alm_sims}  # list for ALM, single for others
for i, a in enumerate(all_names):
    for j, b in enumerate(all_names):
        if a == "ALM" and b == "ALM":
            P[i, j] = 1.0
        elif a == "ALM":
            P[i, j] = np.mean([precision_at_k(asim, model_sims[b], 15) for asim in alm_sims])
        elif b == "ALM":
            P[i, j] = np.mean([precision_at_k(model_sims[a], asim, 15) for asim in alm_sims])
        else:
            P[i, j] = precision_at_k(model_sims[a], model_sims[b], 15)

plt.figure(figsize=(7, 6))
sns.heatmap(P, annot=True, fmt=".2f", xticklabels=all_names, yticklabels=all_names,
            cmap="viridis", vmin=0, vmax=1)
plt.title("P@15 alignment (108 instructions, regenerated embeddings)")
plt.tight_layout()
plt.savefig("figures_emb/repro_heatmap_108.png", dpi=150)
print("\nsaved figures_emb/repro_heatmap_108.png")

# ============================ FIG 5: Procrustes =============================
def procrustes_disparity(A, B, dim=64):
    d = min(dim, A.shape[1], B.shape[1], A.shape[0])
    Ar = PCA(n_components=d).fit_transform(A)
    Br = PCA(n_components=d).fit_transform(B)
    _, _, disp = procrustes(Ar, Br)
    return disp

print("\n==================== Procrustes disparity (ALM vs model) ========")
proc = {}
for m in order:
    vals = [procrustes_disparity(a, models[m]) for a in alm_reps]
    proc[m] = vals
    print(f"  {m:10s} median={np.median(vals):.3f}  mean={np.mean(vals):.3f}")

plt.figure(figsize=(8, 5))
data = [proc[m] for m in order]
sns.violinplot(data=data)
plt.xticks(range(len(order)), order)
plt.ylabel("Procrustes disparity")
plt.title("Procrustes disparity vs ALM (108 instructions)")
plt.tight_layout()
plt.savefig("figures_emb/repro_procrustes_108.png", dpi=150)
print("saved figures_emb/repro_procrustes_108.png")
print("\nDONE.")

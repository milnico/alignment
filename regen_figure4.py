"""
Regenerate Figure 4 (P@k violin plots, k = 1,5,10,15) on the committed 108-row
embeddings so it matches the updated Table 3 / Fig 3 / Fig 6, and print the two
numbers the Results text quotes:
  - inter-decoder-LLM P@15 (the "0.83-0.93" sentence)
  - Procrustes median disparity per model (the "0.75-0.80" sentence)

ALM is aggregated over the 6 committed replications, exactly as in
reproduce_108.py (ALM kept in native float32 to avoid determiner tie drift).

Writes: paper/draft/Figure4.png        (previous image backed up by the caller)
        figures_emb/repro_violin_108.png  (dashboard copy)
"""
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from scipy.spatial import procrustes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("figures_emb", exist_ok=True)
rng = np.random.default_rng(0)
N = 108

alm_files = ["EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy"] + \
            [f"EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_{i}.npy" for i in range(1, 6)]
alm_reps = [np.squeeze(np.load(f)) for f in alm_files]           # float32, as reproduce_108
alm_sims = [cosine_similarity(a) for a in alm_reps]

model_files = {
    "Clip":     "clip_embeddings_108.npy",
    "Bert":     "bert_base_embeddings_108.npy",
    "Blip":     "blip_embeddings_108.npy",
    "Qwen":     "qwen_embeddings_108.npy",
    "Llama":    "llama_embeddings_108.npy",
    "DeepSeek": "deepseek_embeddings_108.npy",
}
models = {k: np.squeeze(np.load(v)).astype(np.float64) for k, v in model_files.items()}
rnd = rng.standard_normal((N, 128))
models["RANDOM"] = rnd / np.linalg.norm(rnd, axis=1, keepdims=True)
model_sims = {k: cosine_similarity(v) for k, v in models.items()}
order = ["Clip", "Bert", "Blip", "Qwen", "Llama", "DeepSeek", "RANDOM"]


def precision_at_k(A, B, k):
    A = A.copy(); B = B.copy()
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]
    tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(A.shape[0])])


# ---------------- Figure 4: violin P@k across k = 1,5,10,15 -------------------
ks = [1, 5, 10, 15]
dist = {k: {m: [precision_at_k(asim, model_sims[m], k) for asim in alm_sims]
            for m in order} for k in ks}

fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
for ax, k in zip(axes, ks):
    data = [dist[k][m] for m in order]
    sns.violinplot(data=data, ax=ax, cut=0, inner="box")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=40, ha="right")
    ax.set_title(f"P@{k}")
    ax.set_ylim(-0.02, 1.0)
axes[0].set_ylabel("Precision@k (ALM vs model)")
plt.tight_layout()
plt.savefig("paper/draft/Figure4.png", dpi=150)
plt.savefig("figures_emb/repro_violin_108.png", dpi=150)
print("saved paper/draft/Figure4.png and figures_emb/repro_violin_108.png")

print("\nmean P@k (should match Table 3):")
print(f"{'model':9s}" + "".join(f"  k={k:<2d}" for k in ks))
for m in order:
    print(f"{m:9s}" + "".join(f"  {np.mean(dist[k][m]):.2f}" for k in ks))

# ---------------- inter-LLM P@15 (for the 0.83-0.93 sentence) -----------------
print("\n=== inter-decoder-LLM P@15 ===")
dec = ["Qwen", "Llama", "DeepSeek"]
vals = []
for i in range(len(dec)):
    for j in range(i + 1, len(dec)):
        p = precision_at_k(model_sims[dec[i]], model_sims[dec[j]], 15)
        vals.append(p)
        print(f"  {dec[i]}-{dec[j]}: {p:.3f}")
print(f"  decoder-only range: {min(vals):.2f}-{max(vals):.2f}")
print("  (incl. BERT:)")
for a in dec:
    print(f"  Bert-{a}: {precision_at_k(model_sims['Bert'], model_sims[a], 15):.3f}")

# ---------------- Procrustes medians (for the 0.75-0.80 sentence) -------------
def procrustes_disparity(A, B, dim=64):
    d = min(dim, A.shape[1], B.shape[1], A.shape[0])
    Ar = PCA(n_components=d).fit_transform(A)
    Br = PCA(n_components=d).fit_transform(B)
    _, _, disp = procrustes(Ar, Br)
    return disp

print("\n=== Procrustes median disparity (ALM vs model) ===")
for m in order:
    vv = [procrustes_disparity(a, models[m]) for a in alm_reps]
    print(f"  {m:9s} median={np.median(vv):.3f}")
print("\nDONE.")

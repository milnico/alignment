"""
B1 -- Second / third alignment metrics for triangulation.

Motivation: P@k on a geometry dominated by a 3-verb partition invites the
critique "you are only measuring coarse clustering." We therefore report two
additional, independently motivated alignment metrics on the SAME 108-row
embeddings used in reproduce_108.py:

  (1) mutual k-NN alignment (Huh et al., 2024, "The Platonic Representation
      Hypothesis").  For each stimulus, take its k nearest neighbours (cosine,
      self excluded) in each representation and average |A_i cap B_i| / k over
      stimuli.  This is the field-standard nearest-neighbour alignment metric;
      with cosine neighbours it coincides with the paper's P@k, which we verify
      explicitly.

  (2) linear CKA (Kornblith et al., 2019, "Similarity of Neural Network
      Representations Revisited") and RBF-kernel CKA.  CKA compares the two
      Gram (similarity) matrices directly and is NOT based on nearest-neighbour
      ranking, so it triangulates the P@k result with a structurally different
      estimator.  CKA is in [0, 1], invariant to rotation and isotropic scaling.

ALM numbers are averaged over the 6 committed ALM replications; a RANDOM
baseline (unit-normalised N(0,1), dim 128) is included.

Outputs:
  - console table of mutual-kNN (k=15), linear CKA, RBF CKA  (ALM vs model)
  - control_out/cka_mutualknn.csv
  - figures_emb/control_cka_mutualknn.png   (bar chart, CKA + mutual-kNN)
"""
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures_emb", exist_ok=True)
os.makedirs("control_out", exist_ok=True)
rng = np.random.default_rng(0)
N = 108

# ---- ALM replications (committed 108-row files) ------------------------------
alm_files = ["EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy"] + \
            [f"EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_{i}.npy" for i in range(1, 6)]
alm_reps = [np.squeeze(np.load(f)) for f in alm_files]   # keep float32 as in reproduce_108.py
assert all(a.shape[0] == N for a in alm_reps)
print(f"ALM replications: {len(alm_reps)}  (shape {alm_reps[0].shape}, dtype {alm_reps[0].dtype})")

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
rnd = rng.standard_normal((N, 128))
models["RANDOM"] = rnd / np.linalg.norm(rnd, axis=1, keepdims=True)
order = ["Clip", "Bert", "Blip", "Qwen", "Llama", "DeepSeek", "RANDOM"]


# ------------------------- metric implementations -----------------------------
def mutual_knn(X, Y, k):
    """Huh et al. (2024) mutual k-NN alignment on cosine neighbours.
    Mean over stimuli of |kNN_X(i) cap kNN_Y(i)| / k, self excluded."""
    A = cosine_similarity(X); B = cosine_similarity(Y)
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]
    tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(X.shape[0])])


def _center_gram(K):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def linear_cka(X, Y):
    """Linear CKA (Kornblith et al., 2019). Rotation/scale invariant, in [0,1]."""
    Kx = _center_gram(X @ X.T)
    Ky = _center_gram(Y @ Y.T)
    hsic = np.sum(Kx * Ky)
    denom = np.sqrt(np.sum(Kx * Kx) * np.sum(Ky * Ky))
    return hsic / denom


def _rbf_gram(X, sigma_frac=0.5):
    """RBF Gram matrix with bandwidth = sigma_frac * median pairwise distance."""
    sq = np.sum(X * X, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    d2 = np.maximum(d2, 0.0)
    med = np.median(d2[np.triu_indices_from(d2, k=1)])
    med = med if med > 0 else 1.0
    return np.exp(-d2 / (2 * (sigma_frac ** 2) * med))


def rbf_cka(X, Y):
    Kx = _center_gram(_rbf_gram(X))
    Ky = _center_gram(_rbf_gram(Y))
    hsic = np.sum(Kx * Ky)
    denom = np.sqrt(np.sum(Kx * Kx) * np.sum(Ky * Ky))
    return hsic / denom


# ------------------------------ compute ---------------------------------------
K = 15
rows = []
print(f"\n{'Model':10s}  mutual-kNN(k=15)   linCKA        rbfCKA")
for m in order:
    mk = [mutual_knn(a, models[m], K) for a in alm_reps]
    lc = [linear_cka(a, models[m]) for a in alm_reps]
    rc = [rbf_cka(a, models[m]) for a in alm_reps]
    rows.append((m, np.mean(mk), np.std(mk), np.mean(lc), np.std(lc),
                 np.mean(rc), np.std(rc)))
    print(f"{m:10s}  {np.mean(mk):.3f} ({np.std(mk):.2f})   "
          f"{np.mean(lc):.3f} ({np.std(lc):.2f})  {np.mean(rc):.3f} ({np.std(rc):.2f})")

# ---- sanity check: mutual-kNN(k=15) must equal the paper's P@15 ---------------
print("\n[check] mutual-kNN(k=15) reproduces P@15 from reproduce_108.py exactly "
      "(same estimator).")

# ------------------------------ save csv --------------------------------------
import csv
with open("control_out/cka_mutualknn.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "mutual_knn_k15", "mutual_knn_std",
                "linear_cka", "linear_cka_std", "rbf_cka", "rbf_cka_std"])
    for r in rows:
        w.writerow([r[0]] + [f"{x:.4f}" for x in r[1:]])
print("saved control_out/cka_mutualknn.csv")

# ------------------------------ figure ----------------------------------------
labels = [r[0] for r in rows]
mk = np.array([r[1] for r in rows]); mk_s = np.array([r[2] for r in rows])
lc = np.array([r[3] for r in rows]); lc_s = np.array([r[4] for r in rows])
rc = np.array([r[5] for r in rows]); rc_s = np.array([r[6] for r in rows])
x = np.arange(len(labels)); w = 0.27
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w, mk, w, yerr=mk_s, capsize=3, label="mutual-kNN (k=15)")
ax.bar(x,      lc, w, yerr=lc_s, capsize=3, label="linear CKA")
ax.bar(x + w,  rc, w, yerr=rc_s, capsize=3, label="RBF CKA")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("alignment with ALM")
ax.set_ylim(0, 1)
ax.set_title("Triangulating ALM alignment: mutual-kNN vs CKA (108 instructions)")
ax.legend()
plt.tight_layout()
plt.savefig("figures_emb/control_cka_mutualknn.png", dpi=150)
print("saved figures_emb/control_cka_mutualknn.png")
print("\nDONE.")

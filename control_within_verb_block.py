"""
B3 -- How much of P@k is the 3-verb partition vs finer structure?

The 108 instructions form three contiguous verb blocks of 36:
    go to           [  0 : 36)
    pick up         [ 36 : 72)
    stay away from  [ 72 :108)
Within each block the stimuli vary only in determiner (a/the), color (6) and
object (3).  A sceptic can argue that the high cross-model P@k merely reflects
agreement on this coarse 3-way action partition (any two spaces that both put
the three verb clusters apart will score high at large k).

This script removes that partition and asks whether the FINER structure still
aligns, in two complementary ways:

  (1) WITHIN-BLOCK P@k.  For every stimulus we restrict its nearest-neighbour
      list to the 35 other stimuli of the SAME verb block, so the verb partition
      is held constant and only determiner/color/object structure can drive the
      overlap.  P@k is averaged within each block and across blocks, for
      k = 1, 3, 5, 10.  A within-block RANDOM baseline (shuffled embeddings
      inside each block) gives the chance level at each k and block size.

  (2) BLOCK-MEAN-RESIDUAL P@k.  We subtract, from every embedding, the mean of
      its verb block (removing the additive 3-way partition) and recompute the
      ordinary 108-wide P@k on the residuals.  If the alignment were only the
      partition this would collapse to chance; if finer structure is shared it
      survives.

ALM numbers are averaged over the 6 committed ALM replications.

Outputs:
  - console tables for (1) and (2)
  - control_out/within_verb_block.csv
  - control_out/block_residual_pk.csv
  - figures_emb/control_within_verb_block.png
"""
import os
import csv
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures_emb", exist_ok=True)
os.makedirs("control_out", exist_ok=True)
rng = np.random.default_rng(0)
N = 108
BLOCKS = [(0, 36), (36, 72), (72, 108)]        # go to / pick up / stay away from
BLOCK_NAMES = ["go to", "pick up", "stay away from"]

# ---- ALM replications --------------------------------------------------------
alm_files = ["EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy"] + \
            [f"EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_{i}.npy" for i in range(1, 6)]
alm_reps = [np.squeeze(np.load(f)) for f in alm_files]   # keep float32 as in reproduce_108.py
assert all(a.shape[0] == N for a in alm_reps)
print(f"ALM replications: {len(alm_reps)}  (shape {alm_reps[0].shape}, dtype {alm_reps[0].dtype})")

# ---- LLM/VLM embeddings ------------------------------------------------------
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
order = ["Clip", "Bert", "Blip", "Qwen", "Llama", "DeepSeek", "RANDOM"]


def precision_at_k_sub(simA, simB, k, idx):
    """P@k restricted to the stimuli in `idx` (block-local neighbours only)."""
    A = simA[np.ix_(idx, idx)].copy()
    B = simB[np.ix_(idx, idx)].copy()
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]
    tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(len(idx))])


def within_block_pk(X, Y, k):
    """Mean within-block P@k across the three verb blocks."""
    sX = cosine_similarity(X); sY = cosine_similarity(Y)
    vals = [precision_at_k_sub(sX, sY, k, list(range(a, b))) for a, b in BLOCKS]
    return np.mean(vals)


def remove_block_mean(X):
    """Subtract the verb-block mean from every row (kills the 3-way partition)."""
    R = X.copy()
    for a, b in BLOCKS:
        R[a:b] -= R[a:b].mean(axis=0, keepdims=True)
    return R


def precision_at_k_full(simA, simB, k):
    A = simA.copy(); B = simB.copy()
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]
    tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(A.shape[0])])


# ==================== (1) WITHIN-BLOCK P@k ====================================
ks = [1, 3, 5, 10]
print("\n==================== WITHIN-VERB-BLOCK P@k (ALM vs model) ============")
print("   (neighbours restricted to the 35 same-verb stimuli; block size 36)")
print(f"{'Model':10s}" + "".join(f"   k={k:<2d}" for k in ks))
within = {}
for m in order:
    row = {}
    for k in ks:
        vals = [within_block_pk(a, models[m], k) for a in alm_reps]
        row[k] = (np.mean(vals), np.std(vals))
    within[m] = row
    print(f"{m:10s}" + "".join(f"  {row[k][0]:.2f}" for k in ks))

# within-block RANDOM chance: shuffle labels inside each block, 200 draws
print("\nWithin-block chance level (shuffle within block, 200 draws):")
chance = {}
base = alm_reps[0]
for k in ks:
    cs = []
    for _ in range(200):
        Y = models["Llama"].copy()
        for a, b in BLOCKS:
            Y[a:b] = Y[a:b][rng.permutation(b - a)]
        cs.append(within_block_pk(base, Y, k))
    chance[k] = (np.mean(cs), np.std(cs))
    print(f"   k={k:<2d}  chance = {np.mean(cs):.3f} (+/- {np.std(cs):.3f})  "
          f"[= k/35 = {k/35:.3f}]")

# ==================== (2) BLOCK-MEAN-RESIDUAL P@k =============================
print("\n==================== BLOCK-MEAN-RESIDUAL P@15 (partition removed) ====")
print(f"{'Model':10s}   P@15_full   P@15_residual")
resid = {}
alm_res = [remove_block_mean(a) for a in alm_reps]
for m in order:
    Yr = remove_block_mean(models[m])
    full = [precision_at_k_full(cosine_similarity(a), cosine_similarity(models[m]), 15)
            for a in alm_reps]
    res = [precision_at_k_full(cosine_similarity(ar), cosine_similarity(Yr), 15)
           for ar in alm_res]
    resid[m] = (np.mean(full), np.mean(res), np.std(res))
    print(f"{m:10s}   {np.mean(full):.2f}        {np.mean(res):.2f} ({np.std(res):.2f})")

# ------------------------------ save csv --------------------------------------
with open("control_out/within_verb_block.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model"] + [f"within_pk{k}" for k in ks] +
               [f"within_pk{k}_std" for k in ks])
    for m in order:
        w.writerow([m] + [f"{within[m][k][0]:.4f}" for k in ks] +
                   [f"{within[m][k][1]:.4f}" for k in ks])
    w.writerow([])
    w.writerow(["chance"] + [f"{chance[k][0]:.4f}" for k in ks] +
               [f"{chance[k][1]:.4f}" for k in ks])
print("\nsaved control_out/within_verb_block.csv")

with open("control_out/block_residual_pk.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "pk15_full", "pk15_residual", "pk15_residual_std"])
    for m in order:
        w.writerow([m] + [f"{x:.4f}" for x in resid[m]])
print("saved control_out/block_residual_pk.csv")

# ------------------------------ figure ----------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# left: within-block P@k across k
for m in order:
    style = "--" if m == "RANDOM" else "-"
    ax1.plot(ks, [within[m][k][0] for k in ks], style, marker="o", label=m)
ax1.plot(ks, [chance[k][0] for k in ks], "k:", marker="x", label="within-block chance")
ax1.set_xlabel("k"); ax1.set_ylabel("within-block P@k")
ax1.set_title("(a) Within-verb-block alignment\n(verb partition held constant)")
ax1.legend(fontsize=8); ax1.set_ylim(0, 1)

# right: full vs block-residual P@15
x = np.arange(len(order)); w = 0.38
ax2.bar(x - w/2, [resid[m][0] for m in order], w, label="P@15 full")
ax2.bar(x + w/2, [resid[m][1] for m in order], w,
        yerr=[resid[m][2] for m in order], capsize=3, label="P@15 block-residual")
ax2.set_xticks(x); ax2.set_xticklabels(order, rotation=30, ha="right")
ax2.set_ylabel("P@15"); ax2.set_ylim(0, 1)
ax2.set_title("(b) Partition removed (block-mean subtracted)")
ax2.legend()
plt.tight_layout()
plt.savefig("figures_emb/control_within_verb_block.png", dpi=150)
print("saved figures_emb/control_within_verb_block.png")
print("\nDONE.")

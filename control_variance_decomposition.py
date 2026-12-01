"""
CONTROL 1 -- Factor variance decomposition of each model's 108-instruction
embedding geometry.

Reviewer concern: the high ALM<->LLM alignment might be driven by shared
color/object/template structure rather than action semantics, because all 108
instructions share the template [Verb] + det + [Color] + [Object].

This script measures, for each model, how much of its embedding variance is
organized by each factor of the stimulus design:
    verb (3)  x  object (3)  x  color (6)  x  determiner (2)  = 108
using multivariate eta^2 (fraction of total sum-of-squares explained by the
between-group means of a factor).

Key point it establishes: the ALM encodes ~0 color/object variance (those
factors do not change the required behavior), so shared color/object CANNOT
drive ALM<->LLM alignment -- the ALM has no such structure to share. Alignment
tracks the VERB (action) axis, and the weakly-aligned VLMs (CLIP/BLIP) are
precisely the color/object-dominated ones.

Outputs:
    - printed eta^2 table
    - control_out/variance_decomposition.csv
    - figures_emb/control_variance_decomposition.png
Run:
    export PATH="/home/nac/anaconda3/envs/llm_train/bin:$PATH"
    python3 control_variance_decomposition.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures_emb", exist_ok=True)
os.makedirs("control_out", exist_ok=True)
N = 108
COLORS = ["red", "green", "grey", "yellow", "purple", "blue"]


# ---------- stimulus factor parsing ------------------------------------------
def parse_factors(missions):
    verb, det, color, obj = [], [], [], []
    for s in missions:
        t = str(s).split()
        ci = [i for i, x in enumerate(t) if x in COLORS][0]
        verb.append(" ".join(t[:ci - 1]))
        det.append(t[ci - 1])
        color.append(t[ci])
        obj.append(t[-1])
    return (np.array(verb), np.array(obj), np.array(color), np.array(det))


missions = np.load("Missions_ALL.npy", allow_pickle=True)
assert len(missions) == N
verb, obj, color, det = parse_factors(missions)
factors = {"verb": verb, "object": obj, "color": color, "determiner": det}


# ---------- model loading (same convention as reproduce_108.py) --------------
# ALM: average eta^2 over the committed replications.
alm_files = [
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_1.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_2.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_3.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_4.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_5.npy",
]
alm_reps = [np.squeeze(np.load(f)).astype(np.float64) for f in alm_files if os.path.exists(f)]

model_files = {
    "Llama":    "llama_embeddings_108.npy",
    "Qwen":     "qwen_embeddings_108.npy",
    "DeepSeek": "deepseek_embeddings_108.npy",
    "Bert":     "bert_base_embeddings_108.npy",
    "Clip":     "clip_embeddings_108.npy",
    "Blip":     "blip_embeddings_108.npy",
}
models = {k: np.squeeze(np.load(v)).astype(np.float64) for k, v in model_files.items()}


# ---------- multivariate eta^2 ------------------------------------------------
def eta2(X, labels):
    """Fraction of total SS explained by the grouping `labels` (0..1)."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)          # per-dim z-score
    mu = X.mean(0)
    sst = ((X - mu) ** 2).sum()
    ssb = 0.0
    for g in np.unique(labels):
        Xg = X[labels == g]
        ssb += len(Xg) * ((Xg.mean(0) - mu) ** 2).sum()
    return ssb / sst


rows = {}
# ALM (mean +/- std over reps)
alm_eta = {f: np.array([eta2(a, lab) for a in alm_reps]) for f, lab in factors.items()}
rows["ALM"] = {f: (v.mean(), v.std()) for f, v in alm_eta.items()}
for name, X in models.items():
    rows[name] = {f: (eta2(X, lab), 0.0) for f, lab in factors.items()}

order = ["ALM", "Llama", "Qwen", "DeepSeek", "Bert", "Clip", "Blip"]
order = [m for m in order if m in rows]
fac_order = ["verb", "object", "color", "determiner"]

# ---------- print + csv -------------------------------------------------------
print("\nMultivariate eta^2  (fraction of embedding variance explained by each factor)")
print(f"{'model':9s}" + "".join(f"{f:>12s}" for f in fac_order))
for m in order:
    print(f"{m:9s}" + "".join(f"{rows[m][f][0]:12.2f}" for f in fac_order))

with open("control_out/variance_decomposition.csv", "w") as fh:
    fh.write("model," + ",".join(fac_order) + "\n")
    for m in order:
        fh.write(m + "," + ",".join(f"{rows[m][f][0]:.4f}" for f in fac_order) + "\n")
print("\nsaved control_out/variance_decomposition.csv")

# ---------- figure ------------------------------------------------------------
x = np.arange(len(order))
w = 0.2
colors_bar = {"verb": "#2c7fb8", "object": "#7fcdbb", "color": "#fdae6b", "determiner": "#bdbdbd"}
plt.figure(figsize=(9, 5))
for i, f in enumerate(fac_order):
    vals = [rows[m][f][0] for m in order]
    errs = [rows[m][f][1] for m in order]
    plt.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2,
            label=f, color=colors_bar[f])
plt.xticks(x, order)
plt.ylabel(r"variance explained ($\eta^2$)")
plt.title("What organizes each model's geometry over the 108 instructions")
plt.legend(title="stimulus factor", ncol=4, loc="upper right")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("figures_emb/control_variance_decomposition.png", dpi=150)
print("saved figures_emb/control_variance_decomposition.png")
print("\nDONE.")

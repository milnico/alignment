"""
CONTROL 2 -- Remove the lexical/template confounds and re-test ALM<->model
alignment three ways on the existing 108-row embeddings.

Reviewer concern: alignment (P@k / Procrustes) may be driven by shared
color/object/template rather than action semantics; and Table-2 cosines are
inflated by shared noun phrases.

(A) Entity-residualized alignment.
    Subtract, from every embedding, the mean of its (color, object, determiner)
    cell (54 cells x 3 verbs). This removes the additive contribution of the
    noun phrase, the template, the color and the determiner, leaving the
    action-verb residual. Recompute P@15 and Procrustes ALM vs each model and
    compare to the raw values. If alignment survives, color/object/template are
    ruled out as the driver.

(B) Partial Mantel / partial RSA.
    Partial Spearman correlation between the ALM dissimilarity matrix and each
    model's, controlling simultaneously for shared-color, shared-object,
    shared-determiner, and token-overlap (1 - Jaccard) confound matrices.
    Significance via Mantel permutation (permute the 108 labels).

(C) Zero-overlap (disjoint-entity) verb test.
    Same-action vs opposite-action instruction pairs restricted to pairs with a
    DIFFERENT color AND a DIFFERENT object (content-word overlap = 0 in both
    conditions; only the determiner can coincide). One-tailed Mann-Whitney.
    Same action = same verb; opposite = {go to} vs {stay away from}.

Outputs: printed tables + control_out/residual_mantel_summary.csv
Run:
    export PATH="/home/nac/anaconda3/envs/llm_train/bin:$PATH"
    python3 control_residual_mantel.py
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial import procrustes
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("control_out", exist_ok=True)
os.makedirs("figures_emb", exist_ok=True)
N = 108
COLORS = ["red", "green", "grey", "yellow", "purple", "blue"]
rng = np.random.default_rng(0)


# ---------------- stimulus factors -------------------------------------------
def parse_factors(missions):
    verb, det, color, obj, toks = [], [], [], [], []
    for s in missions:
        t = str(s).split()
        ci = [i for i, x in enumerate(t) if x in COLORS][0]
        verb.append(" ".join(t[:ci - 1]))
        det.append(t[ci - 1]); color.append(t[ci]); obj.append(t[-1])
        toks.append(set(t))
    return np.array(verb), np.array(obj), np.array(color), np.array(det), toks


missions = np.load("Missions_ALL.npy", allow_pickle=True)
verb, obj, color, det, toks = parse_factors(missions)
cell = np.array([f"{c}|{o}|{d}" for c, o, d in zip(color, obj, det)])  # 54 cells


# ---------------- model loading ----------------------------------------------
alm_files = [f for f in [
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_1.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_2.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_3.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_4.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_5.npy"] if os.path.exists(f)]
alm_reps = [np.squeeze(np.load(f)).astype(np.float64) for f in alm_files]

model_files = {
    "Clip": "clip_embeddings_108.npy", "Bert": "bert_base_embeddings_108.npy",
    "Blip": "blip_embeddings_108.npy", "Qwen": "qwen_embeddings_108.npy",
    "Llama": "llama_embeddings_108.npy", "DeepSeek": "deepseek_embeddings_108.npy",
}
models = {k: np.squeeze(np.load(v)).astype(np.float64) for k, v in model_files.items()}
rnd = rng.standard_normal((N, 128))
models["RANDOM"] = rnd / np.linalg.norm(rnd, axis=1, keepdims=True)
order = ["Llama", "Qwen", "DeepSeek", "Bert", "Clip", "Blip", "RANDOM"]


# ---------------- helpers -----------------------------------------------------
def residualize_by_cell(X, cell):
    """Subtract the per-(color,object,determiner)-cell mean -> verb residual."""
    Xr = X.copy()
    for g in np.unique(cell):
        m = cell == g
        Xr[m] = X[m] - X[m].mean(0)
    return Xr


def precision_at_k(simA, simB, k):
    A = simA.copy(); B = simB.copy()
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]; tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(A.shape[0])])


def procrustes_disparity(A, B, dim=64):
    d = min(dim, A.shape[1], B.shape[1], A.shape[0] - 1)
    Ar = PCA(n_components=d).fit_transform(A)
    Br = PCA(n_components=d).fit_transform(B)
    _, _, disp = procrustes(Ar, Br)
    return disp


# ============================================================================
# (A) Entity-residualized P@15 and Procrustes
# ============================================================================
print("=" * 72)
print("(A) ENTITY-RESIDUALIZED ALIGNMENT  (verb residual; NP/color/object/det removed)")
print("=" * 72)
alm_sims_raw = [cosine_similarity(a) for a in alm_reps]
alm_sims_res = [cosine_similarity(residualize_by_cell(a, cell)) for a in alm_reps]
mod_res = {m: residualize_by_cell(models[m], cell) for m in order}
mod_sims_raw = {m: cosine_similarity(models[m]) for m in order}
mod_sims_res = {m: cosine_similarity(mod_res[m]) for m in order}

print(f"{'model':10s} {'P@15 raw':>10s} {'P@15 resid':>11s} {'Proc raw':>10s} {'Proc resid':>11s}")
summary = []
for m in order:
    p_raw = np.mean([precision_at_k(a, mod_sims_raw[m], 15) for a in alm_sims_raw])
    p_res = np.mean([precision_at_k(a, mod_sims_res[m], 15) for a in alm_sims_res])
    d_raw = np.mean([procrustes_disparity(a, models[m]) for a in alm_reps])
    d_res = np.mean([procrustes_disparity(a, mod_res[m]) for a in alm_reps])
    print(f"{m:10s} {p_raw:10.2f} {p_res:11.2f} {d_raw:10.3f} {d_res:11.3f}")
    summary.append((m, p_raw, p_res, d_raw, d_res))


# ============================================================================
# (B) Partial Mantel
# ============================================================================
print("\n" + "=" * 72)
print("(B) PARTIAL MANTEL  (ALM vs model | shared-color, -object, -det, token-Jaccard)")
print("=" * 72)
iu = np.triu_indices(N, 1)


def rdm(sim):
    return (1.0 - sim)[iu]


def confound_same(labels):
    M = (labels[:, None] != labels[None, :]).astype(float)  # 0 same, 1 diff
    return M[iu]


def token_jaccard_dissim():
    M = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            a, b = toks[i], toks[j]
            M[i, j] = 1.0 - len(a & b) / len(a | b)
    return M[iu]


C = np.column_stack([
    confound_same(color), confound_same(obj),
    confound_same(det), token_jaccard_dissim(),
])
C = np.column_stack([np.ones(C.shape[0]), C])  # + intercept


def residual(y):
    beta, *_ = np.linalg.lstsq(C, y, rcond=None)
    return y - C @ beta


alm_rdm_res = residual(np.mean([rdm(s) for s in alm_sims_raw], axis=0))


def partial_mantel_full(model_sim, n_perm=2000):
    yb_full = (1.0 - model_sim)
    yb = residual(yb_full[iu])
    r_obs = spearmanr(alm_rdm_res, yb).statistic
    ge = 1
    for _ in range(n_perm):
        p = rng.permutation(N)
        perm = yb_full[np.ix_(p, p)]
        yp = residual(perm[iu])
        r = spearmanr(alm_rdm_res, yp).statistic
        if r >= r_obs:
            ge += 1
    return r_obs, ge / (n_perm + 1)


# also report the raw (non-partial) Mantel for contrast
print(f"{'model':10s} {'Mantel r':>9s} {'partial r':>10s} {'p(perm)':>9s}")
for m in order:
    full = 1.0 - mod_sims_raw[m]
    r_raw = spearmanr(np.mean([rdm(s) for s in alm_sims_raw], axis=0), full[iu]).statistic
    r_par, p_par = partial_mantel_full(mod_sims_raw[m], n_perm=2000)
    print(f"{m:10s} {r_raw:9.3f} {r_par:10.3f} {p_par:9.4f}")


# ============================================================================
# (C) Zero-overlap (disjoint-entity) verb test
# ============================================================================
print("\n" + "=" * 72)
print("(C) DISJOINT-ENTITY VERB TEST  (diff color AND diff object; content overlap=0)")
print("=" * 72)
same_pairs, opp_pairs = [], []
APPROACH, ESCAPE = "go to", "stay away from"
for i in range(N):
    for j in range(i + 1, N):
        if color[i] == color[j] or obj[i] == obj[j]:
            continue  # require different color AND different object
        if verb[i] == verb[j]:
            same_pairs.append((i, j))
        elif {verb[i], verb[j]} == {APPROACH, ESCAPE}:
            opp_pairs.append((i, j))
print(f"disjoint-entity pairs: same-action={len(same_pairs)}  opposite-action={len(opp_pairs)}")

print(f"{'model':10s} {'same sim':>9s} {'opp sim':>9s} {'U p(1-tail)':>12s}")
for m in order:
    S = cosine_similarity(models[m])
    s_same = np.array([S[i, j] for i, j in same_pairs])
    s_opp = np.array([S[i, j] for i, j in opp_pairs])
    try:
        p = mannwhitneyu(s_same, s_opp, alternative="greater").pvalue
    except ValueError:
        p = float("nan")
    print(f"{m:10s} {s_same.mean():9.3f} {s_opp.mean():9.3f} {p:12.3e}")
# ALM (use first rep)
S = cosine_similarity(alm_reps[0])
s_same = np.array([S[i, j] for i, j in same_pairs])
s_opp = np.array([S[i, j] for i, j in opp_pairs])
p = mannwhitneyu(s_same, s_opp, alternative="greater").pvalue
print(f"{'ALM':10s} {s_same.mean():9.3f} {s_opp.mean():9.3f} {p:12.3e}")

# ---------------- figure: raw vs residualized P@15 ---------------------------
mods = [s[0] for s in summary]
x = np.arange(len(mods)); w = 0.38
plt.figure(figsize=(9, 5))
plt.bar(x - w / 2, [s[1] for s in summary], w, label="raw (with template)", color="#bdbdbd")
plt.bar(x + w / 2, [s[2] for s in summary], w, label="verb residual (NP/color/object/det removed)", color="#2c7fb8")
plt.xticks(x, mods)
plt.ylabel("P@15 alignment with ALM")
plt.title("Alignment survives (and strengthens) after removing the template/noun-phrase")
plt.legend()
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("figures_emb/control_residualized_p15.png", dpi=150)
print("saved figures_emb/control_residualized_p15.png")

# ---------------- csv ---------------------------------------------------------
with open("control_out/residual_mantel_summary.csv", "w") as fh:
    fh.write("model,P15_raw,P15_resid,Proc_raw,Proc_resid\n")
    for m, pr, ps, dr, ds in summary:
        fh.write(f"{m},{pr:.4f},{ps:.4f},{dr:.4f},{ds:.4f}\n")
print("\nsaved control_out/residual_mantel_summary.csv")
print("DONE.")

"""
CONTROL (paraphrase / de-templating) -- test whether ALM<->LLM/VLM alignment
survives when the LLM/VLM inputs are de-templated paraphrases with diverse syntax
and synonym vocabulary (make_paraphrases.py), instead of the rigid
[Verb]+det+[Color]+[Object] template.

The ALM cannot process the paraphrases (closed 16-word vocabulary), so we keep
the ORIGINAL ALM 108 embeddings and compare them, by instruction identity, with
the LLM/VLM embeddings of the paraphrased sentences. If P@15 and Procrustes
remain well above chance, the alignment is not an artifact of the shared
template.

Needs: <name>_embeddings_108.npy (original) and
       <name>_para{1,2}_embeddings_108.npy (generate_embeddings_controls.py).
Output: printed table + control_out/paraphrase_summary.csv + figure.
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial import procrustes
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("control_out", exist_ok=True)
os.makedirs("figures_emb", exist_ok=True)
N = 108
rng = np.random.default_rng(0)

alm_files = [f for f in [
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC.npy", "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_1.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_2.npy", "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_3.npy",
    "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_4.npy", "EXTENDEDTOKENCUSTOM_ALL_PCA_VEC_5.npy"]
    if os.path.exists(f)]
alm_reps = [np.squeeze(np.load(f)).astype(np.float64) for f in alm_files]
alm_sims = [cosine_similarity(a) for a in alm_reps]

order = ["Llama", "Qwen", "DeepSeek", "Bert", "Clip", "Blip"]
stub = {"Llama": "llama", "Qwen": "qwen", "DeepSeek": "deepseek",
        "Bert": "bert_base", "Clip": "clip", "Blip": "blip"}

# paraphrase regimes:
#   lex/tmpl  : UNIFORM frame (fair de-templating)
#   para1/2   : HETEROGENEOUS frames (first attempt; frame becomes a nuisance axis)
KINDS = ["orig", "lex", "tmpl", "para1", "para2"]

# action-class labels for eta^2 diagnostic
COLORS = ["red", "green", "grey", "yellow", "purple", "blue"]
_m = [str(s) for s in np.load("Missions_ALL.npy", allow_pickle=True)]
def _verb(s):
    t = s.split(); ci = [i for i, x in enumerate(t) if x in COLORS][0]; return " ".join(t[:ci - 1])
ACTION = np.array([_verb(s) for s in _m])
def eta2(X, lab):
    X = (X - X.mean(0)) / (X.std(0) + 1e-8); mu = X.mean(0); sst = ((X - mu) ** 2).sum(); ssb = 0.0
    for g in np.unique(lab):
        Xg = X[lab == g]; ssb += len(Xg) * ((Xg.mean(0) - mu) ** 2).sum()
    return ssb / sst


def precision_at_k(simA, simB, k):
    A = simA.copy(); B = simB.copy()
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    ta = np.argsort(-A, axis=1)[:, :k]; tb = np.argsort(-B, axis=1)[:, :k]
    return np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(N)])


def procrustes_disparity(A, B, dim=64):
    d = min(dim, A.shape[1], B.shape[1], A.shape[0] - 1)
    Ar = PCA(n_components=d).fit_transform(A)
    Br = PCA(n_components=d).fit_transform(B)
    _, _, disp = procrustes(Ar, Br)
    return disp


def load(stub_name, kind):
    f = f"{stub_name}_embeddings_108.npy" if kind == "orig" else f"{stub_name}_{kind}_embeddings_108.npy"
    return np.squeeze(np.load(f)).astype(np.float64)


# RANDOM baseline over ALM
rnd = rng.standard_normal((N, 128))
rnd = rnd / np.linalg.norm(rnd, axis=1, keepdims=True)
rnd_sim = cosine_similarity(rnd)
p_rnd = np.mean([precision_at_k(a, rnd_sim, 15) for a in alm_sims])

print("P@15 alignment with original ALM  (UNIFORM = fair de-templating; "
      "HETERO = frame-confounded first attempt)")
print(f"{'model':9s} | {'orig':>5s} {'lex':>5s} {'tmpl':>5s} | {'para1':>6s} {'para2':>6s} "
      f"|| action-eta2: {'orig':>5s} {'lex':>5s} {'tmpl':>5s} {'para1':>6s}")
print("-" * 92)
rows = []
for m in order:
    emb = {k: load(stub[m], k) for k in KINDS}
    sims = {k: cosine_similarity(emb[k]) for k in KINDS}
    p = {k: np.mean([precision_at_k(a, sims[k], 15) for a in alm_sims]) for k in KINDS}
    d = {k: np.mean([procrustes_disparity(a, emb[k]) for a in alm_reps]) for k in KINDS}
    e = {k: eta2(emb[k], ACTION) for k in KINDS}
    print(f"{m:9s} | {p['orig']:5.2f} {p['lex']:5.2f} {p['tmpl']:5.2f} | "
          f"{p['para1']:6.2f} {p['para2']:6.2f} || "
          f"{e['orig']:17.2f} {e['lex']:5.2f} {e['tmpl']:5.2f} {e['para1']:6.2f}")
    rows.append((m, p, d, e))
print("-" * 92)
print(f"RANDOM baseline P@15 = {p_rnd:.2f}")

with open("control_out/paraphrase_summary.csv", "w") as fh:
    fh.write("model," + ",".join(f"P15_{k}" for k in KINDS) + ","
             + ",".join(f"Proc_{k}" for k in KINDS) + ","
             + ",".join(f"actionEta2_{k}" for k in KINDS) + "\n")
    for m, p, d, e in rows:
        fh.write(m + "," + ",".join(f"{p[k]:.4f}" for k in KINDS) + ","
                 + ",".join(f"{d[k]:.4f}" for k in KINDS) + ","
                 + ",".join(f"{e[k]:.4f}" for k in KINDS) + "\n")
print("saved control_out/paraphrase_summary.csv")

# figure: P@15 original vs the two UNIFORM (fair) paraphrase sets
x = np.arange(len(order)); w = 0.26
plt.figure(figsize=(9, 5))
plt.bar(x - w, [r[1]["orig"] for r in rows], w, label="original (templated)", color="#bdbdbd")
plt.bar(x,     [r[1]["lex"] for r in rows], w, label="lexical swap (synonyms)", color="#2c7fb8")
plt.bar(x + w, [r[1]["tmpl"] for r in rows], w, label="new template (cleft)", color="#7fcdbb")
plt.axhline(p_rnd, ls="--", c="k", lw=1, label=f"RANDOM ({p_rnd:.2f})")
plt.xticks(x, order); plt.ylabel("P@15 with original ALM"); plt.ylim(0, 1)
plt.title("ALM alignment under de-templated (uniform) paraphrase of LLM/VLM inputs")
plt.legend(); plt.tight_layout()
plt.savefig("figures_emb/control_paraphrase_p15.png", dpi=150)
print("saved figures_emb/control_paraphrase_p15.png")

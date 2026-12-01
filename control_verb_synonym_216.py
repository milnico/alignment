"""
CONTROL (proper verb-synonym Table 2) on the 216-instruction synonym set
(Missions_Extended.npy), which contains SURFACE-DISTINCT verb synonyms absent
from the 108 set:
    approach = {go to, move towards}
    escape   = {stay away from, escape from, avoid}
    pick up  = {pick up}            (single surface form -> excluded from synonyms)

For each model we compare synonym vs opposite cosine similarity in two regimes:
  (A) matched entity  : same color AND object AND determiner (classic minimal
      pair, but now the verbs differ on the surface -> e.g. "go to a blue ball"
      vs "move towards a blue ball"; opposite = "stay away from a blue ball").
  (B) disjoint entity : different color AND object (content-word overlap = 0;
      e.g. "go to a red ball" vs "move towards the blue key").
One-tailed Mann-Whitney (synonym > opposite).

Needs <name>_embeddings_216.npy (generate_embeddings_controls.py).
Output: printed tables + control_out/verb_synonym_216.csv
"""
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import mannwhitneyu

os.makedirs("control_out", exist_ok=True)
COLORS = ["red", "green", "grey", "yellow", "purple", "blue"]
VERBS = ["go to", "move towards", "pick up", "escape from", "stay away from", "avoid"]
CLASS = {"go to": "approach", "move towards": "approach",
         "stay away from": "escape", "escape from": "escape", "avoid": "escape",
         "pick up": "pickup"}

missions = [str(s) for s in np.load("Missions_Extended.npy", allow_pickle=True)]
N = len(missions)


def parse(s):
    for v in VERBS:
        if s.startswith(v):
            rest = s[len(v):].split()
            return v, rest[0], rest[1], rest[2]   # verb, det, color, obj
verb, det, color, obj = map(np.array, zip(*[parse(s) for s in missions]))
cls = np.array([CLASS[v] for v in verb])

model_files = {
    "Llama": "llama_embeddings_216.npy", "Qwen": "qwen_embeddings_216.npy",
    "DeepSeek": "deepseek_embeddings_216.npy", "Bert": "bert_base_embeddings_216.npy",
    "Clip": "clip_embeddings_216.npy", "Blip": "blip_embeddings_216.npy",
}
order = list(model_files)

SYN_CLASSES = {"approach", "escape"}   # classes that contain >1 surface verb


def build_pairs(disjoint):
    syn, opp = [], []
    for i in range(N):
        if cls[i] not in SYN_CLASSES:
            continue
        for j in range(i + 1, N):
            if cls[j] not in SYN_CLASSES:
                continue
            if verb[i] == verb[j]:
                continue                      # need surface-distinct verbs
            if disjoint:
                if color[i] == color[j] or obj[i] == obj[j]:
                    continue                  # zero content overlap
            else:
                if not (color[i] == color[j] and obj[i] == obj[j] and det[i] == det[j]):
                    continue                  # matched entity
            if cls[i] == cls[j]:
                syn.append((i, j))            # same action, diff verb -> synonym
            else:
                opp.append((i, j))            # approach vs escape -> opposite
    return syn, opp


rows = []
for regime, disjoint in [("matched-entity", False), ("disjoint-entity", True)]:
    syn, opp = build_pairs(disjoint)
    print("=" * 70)
    print(f"{regime}:  synonym pairs={len(syn)}  opposite pairs={len(opp)}")
    print("=" * 70)
    print(f"{'model':10s} {'syn sim':>8s} {'opp sim':>8s} {'U p(1-tail)':>13s}")
    for m in order:
        if not os.path.exists(model_files[m]):
            print(f"{m:10s}  (missing {model_files[m]})"); continue
        S = cosine_similarity(np.squeeze(np.load(model_files[m])).astype(float))
        s_syn = np.array([S[i, j] for i, j in syn])
        s_opp = np.array([S[i, j] for i, j in opp])
        p = mannwhitneyu(s_syn, s_opp, alternative="greater").pvalue
        print(f"{m:10s} {s_syn.mean():8.3f} {s_opp.mean():8.3f} {p:13.2e}")
        rows.append((regime, m, s_syn.mean(), s_opp.mean(), p))
    print()

with open("control_out/verb_synonym_216.csv", "w") as fh:
    fh.write("regime,model,syn_sim,opp_sim,p_value\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.3e}\n")
print("saved control_out/verb_synonym_216.csv")

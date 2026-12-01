# Alignment among Language, Vision and Action Representations

Code and precomputed embeddings for the paper
**"Alignment among Language, Vision and Action Representations"**
(N. Milano & S. Nolfi).

We train a small transformer **Action Language Model (ALM)** on the
[BabyAI](https://github.com/mila-iqia/babyai) platform via behavioral cloning
(language instruction + image → one of six discrete actions). The instruction
encoder's 128-dimensional sentence embedding `E_L` is shaped *only* by the
behavioral-cloning loss (token embeddings start as identity vectors, encoder
weights are random), so its geometry reflects *what the agent must do* rather
than linguistic co-occurrence. We then ask whether that action-grounded geometry
matches the geometry that **LLMs** (LLaMA, Qwen, DeepSeek, BERT) and **VLMs**
(CLIP, BLIP) assign to the *same* instruction strings, using
**Precision@k** on cosine-similarity matrices and **Procrustes** disparity, plus
a battery of lexical/template controls and triangulation metrics (CKA,
mutual-kNN, within-block P@k).

**Headline result:** the ALM aligns strongly with decoder-only LLMs
(P@15 ≈ 0.71–0.75), approaching inter-LLM alignment, and weakly with the
vision–language models (CLIP, BLIP) and BERT.

This repository ships the **precomputed embeddings**, so every table and figure
can be reproduced on a CPU in seconds, with no GPU and no model downloads. The
embedding-extraction scripts are included as well, for anyone who wants to
regenerate the `.npy` files from the original checkpoints.

---

## Repository layout

All scripts read the `.npy` files from the current working directory, so the
repository is intentionally **flat**: run every script from the repository root.

```
.
├── README.md
├── requirements.txt              # analysis deps (CPU only)
├── requirements-embeddings.txt   # extra deps to regenerate embeddings (GPU)
│
├── Reproduction scripts
│   ├── reproduce_108.py              # Table 3 + Fig 3 (heatmap) + Fig 5 (Procrustes)
│   ├── regen_figure4.py              # Fig 4 (P@k violins) + inter-LLM P@15 + Procrustes medians
│
├── Control / robustness scripts
│   ├── control_variance_decomposition.py   # per-factor variance (η²): verb vs color/object
│   ├── control_residual_mantel.py          # entity-residualized P@15 + partial Mantel RSA
│   ├── control_verb_synonym_216.py         # Table 2: surface-distinct verb synonyms (216 set)
│   ├── control_paraphrase.py               # de-templating / lexical-substitution control
│   ├── control_cka_mutualknn.py            # CKA (linear/RBF) + mutual-kNN triangulation
│   └── control_within_verb_block.py        # within-verb-block P@k + block-residual P@15
│
├── Embedding-extraction scripts (GPU; optional)
│   ├── generate_embeddings_108.py              # 108-instruction LLM/VLM embeddings
│   ├── generate_embeddings_controls.py         # 216 verb-synonym set + heterogeneous paraphrases
│   ├── generate_embeddings_paraphrase_uniform.py  # uniform (lex/tmpl) paraphrase embeddings
│   ├── make_paraphrases.py                      # build heterogeneous paraphrase stimuli
│   └── make_paraphrases_uniform.py             # build uniform lex/tmpl paraphrase stimuli
│
├── Stimuli
│   ├── Missions_ALL.npy                 # the 108 instructions (paper's main set)
│   ├── Missions_Extended.npy            # 216 verb-synonym superset
│   ├── paraphrases_108.npy / .txt       # heterogeneous paraphrases
│   └── paraphrases_uniform_108.npy/.txt # uniform lexical / template paraphrases
│
├── ALM embeddings (6 replications)
│   └── EXTENDEDTOKENCUSTOM_ALL_PCA_VEC{,_1..._5}.npy   # (108, 64), float32
│
└── LLM / VLM embeddings
    ├── {clip,bert_base,blip,qwen,llama,deepseek}_embeddings_108.npy
    ├── deepseek_last_embeddings_108.npy               # last-token pooling variant
    ├── {...}_embeddings_216.npy                        # verb-synonym superset
    ├── {...}_lex_embeddings_108.npy                    # lexical-substitution paraphrase
    ├── {...}_tmpl_embeddings_108.npy                   # new-template paraphrase
    └── {...}_para1_embeddings_108.npy / _para2_...     # heterogeneous paraphrases
```

Scripts write their outputs to two directories that are created automatically
(and are git-ignored):

- `figures_emb/` — PNG figures
- `control_out/`  — CSV summaries of the control analyses

---

## Installation

Python 3.10 is recommended.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

That is all you need to reproduce the paper's results. To regenerate the
embeddings from scratch (GPU required), additionally install:

```bash
pip install -r requirements-embeddings.txt
```

---

## Quick start — reproduce the paper

```bash
# Table 3 (P@{1,5,10,15}), Fig 3 heatmap, Fig 5 Procrustes disparities
python reproduce_108.py

# Fig 4 (P@k violin plots) + the inter-LLM P@15 and Procrustes-median numbers
python regen_figure4.py
```

Expected P@15 (ALM vs model), averaged over the 6 ALM replications:

| model    | P@1  | P@5  | P@10 | P@15 |
|----------|------|------|------|------|
| Qwen     | 0.09 | 0.29 | 0.51 | 0.75 |
| DeepSeek | 0.09 | 0.30 | 0.50 | 0.72 |
| Llama    | 0.10 | 0.29 | 0.50 | 0.71 |
| Bert     | 0.06 | 0.22 | 0.37 | 0.51 |
| Clip     | 0.01 | 0.04 | 0.21 | 0.32 |
| Blip     | 0.01 | 0.03 | 0.20 | 0.30 |
| RANDOM   | 0.01 | 0.05 | 0.09 | 0.15 |

## Control / robustness analyses

```bash
python control_variance_decomposition.py   # η²: ALM is verb-dominated; CLIP/BLIP color-dominated
python control_residual_mantel.py          # alignment survives removing the entity/template
python control_verb_synonym_216.py         # Table 2 on surface-distinct synonyms (216 set)
python control_paraphrase.py               # alignment under de-templated / lexically swapped inputs
python control_cka_mutualknn.py            # CKA + mutual-kNN reproduce the P@k ordering
python control_within_verb_block.py        # alignment persists below the 3-way verb partition
```

---

## Regenerating the embeddings (optional, GPU)

The committed `.npy` embeddings were produced with the following checkpoints and
pooling, matching the paper's "Extraction of embeddings" section:

| model    | checkpoint                                 | pooling            | dim  |
|----------|--------------------------------------------|--------------------|------|
| LLaMA    | `unsloth/llama-3-8b-instruct-bnb-4bit`     | mean (last layer)  | 4096 |
| Qwen     | `Qwen/Qwen2.5-3B`                          | mean (last layer)  | 2048 |
| DeepSeek | `deepseek-ai/deepseek-llm-7b-base`         | mean (+ last-token)| 4096 |
| BERT     | `bert-base-uncased`                        | `[CLS]`            | 768  |
| CLIP     | `openai/clip-vit-base-patch32`             | projected text     | 512  |
| BLIP     | `Salesforce/blip-itm-base-coco`            | text-encoder `[CLS]`| 768 |

```bash
python generate_embeddings_108.py            # *_embeddings_108.npy
python make_paraphrases.py                    # paraphrases_108.{npy,txt}
python make_paraphrases_uniform.py            # paraphrases_uniform_108.{npy,txt}
python generate_embeddings_controls.py        # *_embeddings_216.npy + *_para{1,2}_...
python generate_embeddings_paraphrase_uniform.py   # *_lex_... and *_tmpl_...
```

The ALM embeddings (`EXTENDEDTOKENCUSTOM_ALL_PCA_VEC*.npy`) come from the
behavioral-cloning agent and are provided precomputed; training the ALM itself
is outside the scope of this analysis repository.

---

## Notes

- **Reproducibility of BLIP.** The decoder-only LLMs, CLIP and the RANDOM
  baseline reproduce the paper closely. BERT reproduces somewhat higher
  (P@15 ≈ 0.51 vs 0.35 reported). BLIP reproduces *lower* (≈0.30 vs 0.66): no
  tried text extraction exceeded ≈0.30–0.49, which is consistent with BLIP's
  near-random Procrustes disparity (≈0.95). BLIP is therefore reported as
  weakly aligned, grouped with CLIP.
- **float32 for the ALM.** The ALM maps the `a`/`the` determiner variants to
  near-identical vectors, creating nearest-neighbor ties. Keep the ALM
  embeddings in their native float32 (as the scripts do); casting to float64 can
  drift P@k by ≈0.05.
- **108 vs 216.** The main instruction set is the factorial design
  verb(3) × object(3) × color(6) × determiner(2) = **108**. The 216-instruction
  superset (`Missions_Extended.npy`) additionally instantiates the surface
  synonyms of each action (`go to`/`move towards`; `stay away from`/`escape
  from`/`avoid`) and is used only by the verb-synonym control.
- **Determinism.** The RANDOM baseline is seeded (`np.random.default_rng(0)`),
  so results are reproducible run to run.

---

## License

No license file is included; add one before publishing (e.g. MIT or Apache-2.0)
according to your preference.

## Citation

```bibtex
@article{milano_nolfi_alignment,
  title  = {Alignment among Language, Vision and Action Representations},
  author = {Milano, Nicola and Nolfi, Stefano},
  year   = {2026}
}
```

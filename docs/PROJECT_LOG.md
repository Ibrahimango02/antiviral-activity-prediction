# Project log

A running record of what was done, in order, and **why** each choice was made.
Decisions are written down here when they are made rather than reconstructed
afterwards.

This is the raw material the final README is distilled from — not its draft.
The README is a professional findings report: motivation, data, method,
results, ablation, limitations, reproduction. It carries the decisions and the
numbers from this log, stated as conclusions, with no tutorial content. The
plain-language explanations live in `CONCEPTS.md`, which is not published.

Format per entry: what was done, why, what it produced, and anything that
should be stated as a limitation.

---

## Stage 0 — Environment and data availability

**Date:** 2026-12-20

**What was done**

- Created a Python 3.13 virtual environment (`.venv`) in the project folder.
- Installed the CPU-only build of PyTorch, then RDKit, scikit-learn, pandas,
  matplotlib and pytest. Versions pinned in `requirements.txt`.
- Downloaded the MoleculeNet HIV dataset and verified it parses *before*
  writing any modelling code.
- Initialised git, created the private GitHub repo
  `Ibrahimango02/antiviral-activity-prediction`.

**Why these choices**

| Choice | Reason |
| --- | --- |
| Skip DeepChem and Therapeutics Data Commons | Both are heavy dependency trees, and only one CSV was needed. DeepChem also pins older numpy/TensorFlow versions that would conflict with this environment. |
| Skip PyTorch Geometric | It requires matching `torch-scatter` / `torch-sparse` builds that frequently fail to install on CPU-only Windows. A small message-passing model in plain PyTorch has fewer moving parts and is easier to explain. |
| CPU-only torch wheel | No GPU available; the CPU wheel is smaller and the index URL is recorded in `requirements.txt` so the `+cpu` pin resolves on a fresh clone. |
| Verify the download first | The brief required confirming the data exists before building on it. Inventing or substituting data silently would invalidate everything downstream. |

**Environment produced**

```
Python 3.13.0
torch 2.16.0+cpu
rdkit 2026.9.3
scikit-learn 1.10.0
pandas 3.1.2 · numpy 2.5.5 · matplotlib 3.11.2 · pytest 9.2.0
```

**Data source**

NCI Developmental Therapeutics Program AIDS antiviral screen, packaged as a
MoleculeNet benchmark, retrieved from the public DeepChem S3 bucket
(`HIV.csv`, 2.2 MB, 41,127 rows).

Columns: `smiles` (structure), `activity` (original three-way lab call:
CI / CM / CA), `HIV_active` (binary label, 1 where `activity` is CM or CA).

---

## Stage 1 — Data cleaning, scaffold split, leakage tests

**Branch:** `stage-1/data-and-split` → merged to `main`

**What was done**

- `src/data.py` — load the raw CSV, canonicalise SMILES through RDKit, assign
  a Bemis–Murcko scaffold per molecule, deduplicate structures, drop the
  `activity` column.
- `src/split.py` — deterministic and seeded scaffold splits, plus a random
  split retained only as a leakage control.
- `scripts/download_data.py`, `scripts/prepare_data.py`.
- `tests/test_data.py`, `tests/test_split.py` — 41 tests.

**Cleaning outcome**

```
raw rows                     : 41,127
dropped, unparseable SMILES  :       7   (all metal coordination complexes)
dropped, duplicate structures:       0   (checked, not assumed)
acyclic (no Murcko scaffold) :   1,582
final rows                   : 41,120   → 1,443 active (3.51%)
unique scaffolds             :  20,663   → 15,881 singletons (77%)
largest scaffold group       :   2,090   (benzene)
```

**Why these choices**

| Choice | Reason |
| --- | --- |
| Drop the `activity` column | It is a deterministic recoding of the label. Using it as an input is target leakage — the model would read the answer off its own input and score near-perfectly while learning nothing. |
| Scaffold split rather than random | Molecules come in families sharing a core skeleton. A random split puts close relatives in both train and test, so the model can score well by recognising a family rather than learning transferable chemistry. On a diverse screening library this inflates the headline number and says nothing about performance on new chemistry, which is the only question that matters in drug discovery. |
| `includeChirality=False` | Stereochemistry decorates a skeleton rather than constituting a new one. Including it would let a molecule and its own enantiomer land on opposite sides of the split — exactly the leakage being prevented. |
| Acyclic molecules get unique scaffold keys | RDKit returns `""` for a molecule with no rings. Those 1,582 molecules are not a chemical family — they share only the absence of rings — so pooling them under one key would force unrelated molecules into a single split. Unique keys make each a singleton, which can only make the split harder, never leakier. |
| Deduplicate on canonical SMILES | Two rows that canonicalise to the same structure are the same molecule; leaving both in permits molecule-level leakage even when the scaffold split is correct. (None were found here, but the check is in the code.) |
| Split indices written to disk | `data/processed/splits/*.npz` is computed once and loaded by every model. Recomputing the split inside each model script is how a comparison quietly stops being a comparison. |
| Raw data not committed | A download script with an explicit source is better provenance than a committed CSV, and keeps the repo small. |

**Split produced (deterministic)**

| split | molecules | % | actives | positive rate | scaffolds |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 32,896 | 80.0% | 1,235 | 3.75% | 12,439 |
| valid | 4,112 | 10.0% | 117 | 2.85% | 4,112 |
| test | 4,112 | 10.0% | 91 | 2.21% | 4,112 |

Validation and test contain 4,112 scaffolds for 4,112 molecules — **every held-out
molecule is a unique scaffold**. The deterministic split packs the large families
into train, so only singletons remain. This is the hardest honest slice of the data.

**Seeded scaffold splits (test-set actives):** seed 0 → 141, seed 1 → 196, seed 2 → 146.
A 39% swing in how many positives the model is scored against; this is real
uncertainty and is why error bars come from these splits.

**Tests written (the ones that carry the argument)**

- `test_no_scaffold_in_more_than_one_split` — the central guarantee, on all four splits.
- `test_no_molecule_in_more_than_one_split` — asserted separately; an indexing bug would slip past a scaffold-only check.
- `test_split_is_a_partition` — nothing dropped, nothing duplicated.
- `test_split_order_does_not_depend_on_row_order` — shuffling input rows must not change the split, guarding against dependence on pandas row order.
- `test_random_split_leaks_scaffolds` — asserts the random split *does* leak. A control condition: it proves the random-vs-scaffold comparison measures a real effect.
- `test_acyclic_molecules_are_not_pooled` — locks in the empty-scaffold fix.

**Limitation to state plainly**

Scaffold splitting is a *proxy* for novelty, not a guarantee. Two different
Murcko scaffolds can still be chemically similar — swapping a benzene for a
pyridine yields a new scaffold key but a nearly identical molecule — so some
similarity still crosses the split boundary. A stricter alternative is
clustering by fingerprint similarity. Scaffold splitting is the field standard
and keeps the numbers comparable with published work, but the limitation is
real and should be named rather than waited for.

---

## Stage 2 — Fingerprint baselines

**Branch:** `stage-2/fingerprint-baseline`

**What was done**

- `src/features.py` — Morgan fingerprints, radius 2, 2048 bits, binary.
- `src/evaluate.py` — AUROC, AUPRC, AUPRC relative to its chance baseline,
  enrichment factor at 1% and 5%, and a percentile bootstrap interval.
- `scripts/run_baseline.py` — random forest and logistic regression, with
  hyperparameters chosen on validation AUPRC only.
- `tests/test_features.py`, `tests/test_evaluate.py` — 18 further tests
  (59 in total).

**Why these choices**

| Choice | Reason |
| --- | --- |
| Morgan radius 2 / 2048 bits | The ECFP4 convention. Radius 2 captures fragments about the size of a functional group plus its surroundings — large enough to be chemically meaningful, small enough that fragments recur across different molecules, which is what permits generalisation. |
| Binary rather than count fingerprints | Specified in the brief, and for substructure-presence tasks counts rarely help while raising the risk of the model keying on molecule size instead of chemistry. |
| Both random forest and logistic regression | The forest captures fragment interactions; the linear model does not. If they score alike, interactions are not where the signal is — informative either way. |
| AUPRC as the headline metric | With 3.5% positives, AUROC is dominated by the many inactives and can look respectable while the top of the ranking is poor. AUPRC is sensitive to the top of the ranking, which is what a screening campaign consumes. |
| Accuracy excluded from the headline | Predicting "inactive" for everything scores 96.5% accuracy and is useless. |
| Enrichment factor reported | It is the metric a screening chemist actually uses — "if I test the top 1%, how much better than random am I?" — and makes the result legible to a domain audience. |
| No refit on train+validation after selection | Common and usually harmless, but keeping the training set fixed means the reported test score belongs to a model whose training data never touched the data used to pick its hyperparameters. The cleaner story. |
| Small hyperparameter grids | With only ~100–200 validation actives, a large search would mostly fit noise, and it would blow the CPU budget. |
| Test set scored once per configuration | Nothing is ever selected on test. |

**Results:** _pending — run in progress._

---

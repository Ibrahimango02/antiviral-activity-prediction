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

**Models trained**

Both consume the identical 2048-bit Morgan fingerprint, so any difference
between them is attributable to the model class and not to the
representation.

| | Random forest | Logistic regression |
| --- | --- | --- |
| Form | An ensemble of decision trees, each splitting on "is bit *k* set?" and voting | A single weight per bit; the weighted sum of a molecule's set bits is mapped to a probability |
| Can represent fragment interactions | Yes — a tree path conditions one fragment on another | No — each bit contributes independently |
| Configuration | 300 trees, `max_features` in {`sqrt`, 0.05} | L2 penalty, `alpha` in {33.3, 3.33, 0.333} |
| Selected | `max_features='sqrt'` on most splits | `alpha=33.3` (strongest penalty) on every split |
| Fit time | 30–90 s per configuration | under 1 s per configuration |

The pairing is deliberate. The forest can express interactions between
fragments and the linear model cannot, so the gap between them estimates how
much of the signal in this dataset is interaction-driven.

**Metrics reported**

| Metric | Question it answers | Chance baseline |
| --- | --- | --- |
| AUROC | Over every (active, inactive) pair in the test set, in what fraction does the active receive the higher score? | 0.500, independent of class balance |
| AUPRC | Walking down the ranked list, how well is precision sustained as recall increases? Sensitive to the top of the ranking only. | The split's positive rate (0.022–0.033 here) |
| EF @ k% | How many times more actives does the top k% of the ranking contain than a random k% would? | 1.0 |

Accuracy is excluded: at a 3.5% positive rate the majority-class predictor
scores 96.5% while producing no useful ranking.

**Fingerprint diagnostics**

```
shape                 : (41,120, 2048)
mean bits set         : 39.3  (density 1.9%)
minimum bits set      : 3
always-zero bits      : 0
fingerprint-identical : 644 molecules in 281 groups
```

**Test-set results** (hyperparameters chosen on validation AUPRC; the test set
was scored once per configuration)

| Split | Model | AUROC | AUPRC | AUPRC 95% CI | EF @ 1% |
| --- | --- | ---: | ---: | :---: | ---: |
| Random (leakage control) | Random forest | 0.856 | 0.495 | 0.415 – 0.589 | 26.2 |
| Random (leakage control) | Logistic regression | 0.813 | 0.446 | 0.355 – 0.533 | 23.2 |
| Scaffold, seeded (3 seeds) | Random forest | 0.802 ± 0.035 | 0.395 ± 0.021 | — | 17.9 |
| Scaffold, seeded (3 seeds) | Logistic regression | 0.786 ± 0.003 | 0.366 ± 0.024 | — | 18.5 |
| Scaffold, deterministic | Random forest | 0.657 | 0.171 | 0.100 – 0.263 | 17.6 |
| Scaffold, deterministic | Logistic regression | 0.629 | 0.142 | 0.079 – 0.232 | 16.5 |

Chance baselines: AUROC 0.500; AUPRC equals the split's positive rate
(0.022 deterministic, 0.033 random). On the deterministic split the forest's
AUPRC is therefore 7.7× chance; on the random split, 15.2×.

**Findings**

1. **Leakage is worth a factor of 2.9 in AUPRC.** The random forest is
   identical across all three rows; only the split changes. AUPRC falls from
   0.495 (random split) to 0.171 (deterministic scaffold split). Reporting the
   random-split number would have looked like a strong result and been largely
   an artefact of close relatives spanning the split.

2. **The two scaffold variants are not interchangeable** (0.395 vs 0.171).
   Both enforce the same guarantee, but the deterministic variant packs the
   large families into training, leaving validation and test composed entirely
   of singleton scaffolds. It is the strictly harder exam. Both are reported.

3. **The random forest and the logistic regression are not clearly
   distinguishable.** On the seeded splits, 0.395 ± 0.021 against
   0.366 ± 0.024 — the intervals overlap. The honest conclusion is that the
   difference is not resolved by this experiment, not that the forest wins.
   Since the linear model cannot represent fragment interactions and performs
   comparably, most of the usable signal is *which* fragments are present
   rather than which co-occur. This is a useful prior for stage 3.

   Head-to-head, by metric:

   | Split | Metric | Random forest | Logistic regression | Separated? |
   | --- | --- | ---: | ---: | --- |
   | Deterministic | AUROC | **0.657** | 0.629 | Within the bootstrap interval |
   | Deterministic | AUPRC | **0.171** | 0.142 | Intervals overlap heavily (0.100–0.263 vs 0.079–0.232) |
   | Deterministic | EF @ 1% | **17.6** | 16.5 | No |
   | Seeded (3) | AUROC | **0.802 ± 0.035** | 0.786 ± 0.003 | No |
   | Seeded (3) | AUPRC | **0.395 ± 0.021** | 0.366 ± 0.024 | No |
   | Seeded (3) | EF @ 1% | 17.9 | **18.5** | No — the linear model is marginally ahead |

   The forest leads on five of six comparisons, and on none of them by a
   margin exceeding the measured uncertainty. Enrichment at 1% actually
   favours the linear model. The result is stated as parity, not as a win.

   Near-parity between two structurally different models is a positive signal
   about the pipeline: it indicates a genuine, learnable signal in the data
   that does not depend on a particular model class, and it makes a silent
   implementation error less likely, since both models would have to fail
   identically. It also raises the bar for stage 3 — if a linear model over
   fragment presence already reaches most of the available performance, there
   may be limited headroom for a graph network to exploit.

4. **A mediocre AUROC coexists with strong early enrichment.** AUROC 0.657 on
   the deterministic split, yet the top 1% of the ranking contains 17.6× more
   actives than random selection. AUROC averages over the entire ranking,
   where the model orders the mass of inactives poorly; a screening campaign
   only ever tests the top slice. On the metric that matches the use case, the
   model is useful.

5. **Regularisation dominated the hyperparameter search.** The strongest
   setting tested (`alpha = 33.3`) won on every split, and the weakest cost
   roughly 0.1 AUPRC. With 2048 features and ~1,200 training actives, this is
   high-dimensional overfitting behaving exactly as expected.

6. **`max_features` barely mattered** for the forest (0.4165 vs 0.4178
   validation AUPRC on seed 0) while `max_features=0.05` took 2.4× longer to
   fit. `sqrt` was selected on most splits.

**Limitations recorded**

- **Fingerprint-identical molecules straddling the split.** 644 molecules
  share an identical 2048-bit fingerprint with at least one other molecule,
  either as genuine near-duplicates or as hash collisions. Of these, 17 groups
  (40 molecules, **0.10%** of the dataset) straddle a split boundary in the
  deterministic split and 74 groups (189 molecules, 0.46%) in the seeded
  splits. For the fingerprint models these are effectively test items seen in
  training. The magnitude is negligible, and it does not affect the graph
  network, which reads the true molecular graph. Quantified rather than
  assumed.
- **Single model seed.** Model randomness is held fixed at seed 0; the ± here
  is split variance only. Stage 4 varies the model seed as well.
- **No refit on train+validation** after hyperparameter selection, so the
  reported scores slightly understate what the chosen configuration could
  achieve with 10% more training data. Deliberate: it keeps the training set
  disjoint from the selection set.
- **Narrow grids.** Two forest configurations and three regularisation
  strengths. With ~100–200 validation actives a wider search would largely fit
  noise.

**Wall time:** 604 s for all five splits and both model families, on CPU.

---

## Stage 3 — Graph neural network

> **Reproducibility defect found, fixed, and all GIN results recomputed.**
>
> The first GIN runs were not reproducible. Re-running the identical command
> with identical seeds gave different answers:
>
> | | best epochs | test AUPRC (deterministic split) |
> | --- | --- | ---: |
> | first run | 34, 21, 46 | 0.131 ± 0.042 |
> | repeat run | 19, 32, 11 | 0.167 ± 0.006 |
>
> **Cause.** The GINE layer aggregates with `index_add_`, which PyTorch
> documents as non-deterministic: when several threads add into the same row
> the summation order varies, and floating-point addition is not associative.
> Two seeded runs diverged in the last bits of the first epoch's loss
> (0.225786 against 0.226585) and compounded from there. `torch.manual_seed`
> does not cover this, which is why the seeding looked correct on inspection.
>
> **Why a rounding difference moved the headline by 28%.** Early stopping
> selects the epoch with the best validation AUPRC. That curve is noisy and
> nearly flat near its peak, so a difference far below any meaningful
> tolerance flips which epoch wins, and the selected models differ
> substantially on test.
>
> **Fix.** `torch.use_deterministic_algorithms(True)` plus seeding Python's
> `random`, both in `set_seed`. Two consecutive runs are now byte-identical
> across every logged column.
>
> **How it was caught.** Only by accident: saving per-molecule predictions for
> the precision-recall figure required re-running the same command, and the
> numbers moved. Had predictions been saved on the first run, it would not
> have surfaced. The near-miss is the lesson — a result that is never
> recomputed is never checked.
>
> **Scope.** GIN only. Every baseline number reproduced exactly.
>
> All numbers below are from the reproducible runs.

**Why these three models — a ladder of complexity**

| Model | What it establishes |
| --- | --- |
| Logistic regression | The floor. How far a purely linear function of fragment presence can go. Fast, interpretable, no interactions. |
| Random forest | The strong classical baseline. Handles thousands of binary features, captures interactions between fragments, and is famously hard to beat on small, noisy chemistry datasets. |
| GIN | The modern approach. Reads the molecular graph rather than a hashed summary and learns its own features. |

The logic is that the added complexity has to earn its place. If the graph
network cannot beat the two cheap models, the finding is that the complexity
does not pay off on this data — a legitimate result, not a failure.

**Results — deterministic split, 3 model seeds**

| Seed | Best epoch | Validation AUPRC | Test AUROC | Test AUPRC |
| --- | ---: | ---: | ---: | ---: |
| 0 | 26 | 0.358 | 0.638 | 0.105 |
| 1 | 13 | 0.305 | 0.643 | 0.164 |
| 2 | 26 | 0.329 | 0.631 | 0.167 |
| **Mean** | | | **0.637 ± 0.006** | **0.145 ± 0.035** |

Seed-to-seed variance in test AUPRC remains large (0.105 to 0.167) even with
training now fully deterministic, so it is a genuine property of the setup
rather than the defect above. The mechanism is the same: early stopping
selects off a noisy, nearly flat validation curve, and different seeds reach
their apparent peak at different epochs (26, 13, 26).

Validation AUPRC again fails to predict test AUPRC — seed 0 has the *best*
validation score of the three and the *worst* test score. In the
deterministic split validation is filled before test, so validation receives
the larger leftover scaffold groups and test the most isolated chemistry
(positive rates 2.85% and 2.21%). The two sets are not drawn from the same
distribution, so selecting on one does not optimise the other.

**Results — seeded scaffold splits, paired across all models**

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.802 ± 0.035 | **0.395 ± 0.021** | 17.9 |
| Logistic regression | 0.786 ± 0.003 | 0.366 ± 0.024 | 18.5 |
| GIN | 0.781 ± 0.015 | 0.348 ± 0.043 | 18.0 |

Paired t-tests over the three splits (same splits for every model):

| Comparison | Metric | Mean difference | t | p |
| --- | --- | ---: | ---: | ---: |
| Forest − GIN | AUPRC | +0.046 | 1.30 | 0.324 |
| Forest − GIN | AUROC | +0.021 | 1.16 | 0.367 |
| Forest − GIN | EF @ 1% | −0.10 | −0.13 | 0.912 |
| LogReg − GIN | AUPRC | +0.017 | 1.28 | 0.330 |
| LogReg − GIN | AUROC | +0.005 | 0.58 | 0.620 |
| LogReg − GIN | EF @ 1% | +0.53 | 0.94 | 0.444 |

**Findings**

1. **No difference between any pair of models is statistically significant**
   on any metric. The ordering by mean is consistent — forest, logistic
   regression, GIN — but with three splits the evidence does not establish
   that ordering as real.

2. **This reverses the pre-fix conclusion.** The earlier results reported
   logistic regression beating the GIN significantly (AUPRC p = 0.034). After
   the determinism fix that comparison is p = 0.330. The significant result
   was an artefact of the non-reproducible runs, which happened to produce
   consistent per-split differences. Recorded explicitly because a conclusion
   that does not survive a bug fix is worth more as a cautionary record than
   quietly deleted.

3. **The graph network does not beat the fingerprint baselines**, and it is
   no longer demonstrably worse than them either. The defensible statement is
   that on this dataset, at this scale, with this much tuning, a learned
   graph representation buys nothing measurable over a hashed fingerprint.

4. **On early enrichment all three are indistinguishable** (17.9, 18.5, 18.0).
   EF @ 1% is the metric that maps to practice — which compounds get sent to
   the lab. On the measure a chemist would act on, a 2010 hand-designed
   fingerprint and a learned graph network perform identically.

5. **The epoch at which the network peaked varied widely** across splits
   (42, 19, 39) and seeds (26, 13, 26), consistent with optimising from
   roughly 1,100 training actives.

**The two split protocols side by side**

Deterministic scaffold split (every test molecule a unique scaffold, 91 actives):

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.657 | **0.171** | 17.6 |
| Logistic regression | 0.629 | 0.142 | 16.5 |
| GIN | 0.637 ± 0.006 | 0.145 ± 0.035 | 13.2 |

Seeded scaffold splits (three splits, averaged):

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.802 ± 0.035 | **0.395 ± 0.021** | 17.9 |
| Logistic regression | 0.786 ± 0.003 | 0.366 ± 0.024 | 18.5 |
| GIN | 0.781 ± 0.015 | 0.348 ± 0.043 | 18.0 |

Random split, leakage control:

| Model | AUROC | AUPRC |
| --- | ---: | ---: |
| Random forest | 0.856 | **0.495** |
| Logistic regression | 0.813 | 0.446 |
| GIN | 0.810 | 0.455 |

Identical models, code and molecules. The only difference is how the held-out
set was chosen, and AUPRC roughly triples between the hardest and easiest
protocol.

![Test AUPRC for all three models across the three split protocols. Scores
fall from roughly 0.45-0.50 on the random split to 0.14-0.17 on the
deterministic scaffold split, against per-protocol chance levels of 3.3%,
3.9% and 2.2%.](figures/auprc-by-split.svg)

The chance line is drawn per protocol rather than once across the figure.
Chance AUPRC equals the positive rate of the test set being scored, and the
three protocols hold out test sets with different positive rates — 3.3%, 3.9%
and 2.2%. A single line would be wrong for two of the three groups, and would
understate the deterministic bars most, which are the ones furthest above
their own chance level (0.171 against 2.2%, a factor of 7.7, versus 0.495
against 3.3%, a factor of 15). Each level is computed from the saved
predictions, so it covers exactly the test sets the bars summarise.

![Precision-recall curves for all three models under both scaffold
protocols: the deterministic split with the GIN at three seeds, and seeded
split 0.](figures/precision-recall.svg)

Both scaffold protocols are shown rather than the deterministic split alone.
The deterministic panel is the pessimistic case — every test molecule an
unseen scaffold, and the fill-order flaw recorded below leaves it with the
rarest actives — so presenting it by itself would show the models only under
the one protocol this log criticises. The seeded panel is the same comparison
without that flaw. The GIN appears three times in the left panel because
three seeds were trained on that one fixed test set, so the spread between
those lines is training variance alone, with no split variance mixed in.

Both panels fall steeply: precision is high while only the most confident
handful are flagged and collapses as recall rises. That is the same fact as
the near-constant EF @ 1% — these models are useful for ranking a shortlist,
not for recovering every active.

Three observations:

- **The ranking by mean is stable across all three protocols** — forest,
  then logistic regression and GIN close together. None of the gaps is
  statistically established.
- **EF @ 1% barely moves** (13–18 against 18–19) while AUPRC triples. The
  models remain roughly as good at placing a handful of true actives at the
  very top; what the harder split destroys is the ordering below that.
- **Error bars appear on only some rows.** The baseline rows on the
  deterministic and random splits are single runs: one fixed split, one
  model seed, so there is nothing to average. The GIN row on the
  deterministic split averages three model seeds. A 300-tree forest is
  already an average over many randomised trees and varies little, but the
  asymmetry is stated rather than left to be read as an accident.

**Ranking versus superiority — what the results license**

The random forest scored highest on all three protocols: 0.495, 0.395 and
0.171 AUPRC, against the GIN's 0.455, 0.348 and 0.145 and logistic
regression's 0.446, 0.366 and 0.142. That ranking is a fact about these
runs. It does not establish that the forest is the better model.

Winning on all three protocols is weaker evidence than it appears, for two
reasons.

- **The three results are not independent.** All three protocols partition
  the same 41,120 molecules, and the seeded splits are three reshuffles of
  one dataset. A small edge on this particular dataset reappears in each,
  so the three wins are closer to one result observed three times than to
  three confirmations.
- **Ranking first three times is not rare by chance.** With three models, if
  they were genuinely equivalent and the ordering were arbitrary, one
  nominated model tops all three protocols about one time in nine — well
  short of the conventional one-in-twenty bar.

Combined with paired tests that return p = 0.32 and p = 0.33, the supported
statement is: *the random forest ranked highest on all three protocols,
though no pairwise difference reached significance at three splits.* That
claims the observation without the inference.

A concrete illustration of why the caveat matters rather than being
pedantry: the GIN and logistic regression **swap places** between the two
scaffold protocols (0.348 against 0.366 on the seeded splits, 0.145 against
0.142 on the deterministic one). With gaps this small relative to the noise,
their relative order is not a finding.

**Why only the GIN was run with multiple seeds**

A neural network starts from random weights and selects its stopping epoch
off a noisy validation curve, so two seeds produce genuinely different
models — demonstrated here by test AUPRC of 0.105, 0.164 and 0.167 on one
fixed split. Repeated runs are the only way to separate that variance from
the model's actual quality.

The baselines have far less of it. A 300-tree forest is already an average
over many randomised trees, and L2 logistic regression is convex, so it has
one optimum that the solver reaches regardless of seed. Running them three
times would have produced three near-identical numbers.

This is a defensible asymmetry but still an asymmetry, and it is the reason
error bars appear on only some rows of the deterministic table. A missing
error bar means *not measured*, not *measured and found to be zero*.

**Why the precision-recall figure uses these two protocols**

- The **deterministic split** is the pessimistic case and the closest
  analogue to prospective use: every test molecule carries a scaffold absent
  from training.
- It is a **single fixed split**, so each model yields exactly one
  well-defined curve. On the seeded protocol each model produces three
  rankings over three different test sets, and there is no clean way to
  combine them — averaging precision at fixed recall distorts the curve's
  shape, and nine lines are unreadable.
- Three GIN seeds share **one** test set there, so the spread between those
  lines is training variance with no split variance mixed in.
- The **seeded panel** is included because the deterministic split is the
  one this log criticises for its fill order. Showing only the protocol
  whose construction the project itself flags, and only where the models
  look worst, would invite a fair objection.

**Why class weighting may well change nothing**

Stage 4's ablation re-weights the rare positives during training. AUROC and
AUPRC are threshold-free: they depend only on the order of the predictions,
not on where a decision boundary is drawn. Class weighting primarily moves
that boundary. It can change the ordering, but nothing guarantees it
improves it. A null result is a likely and fully reportable outcome — the
value of the ablation is in having tested the assumption rather than
inherited it.

**On the GIN and the random split**

The random split exists only as a leakage control — to show how much a score
inflates when scaffolds are allowed to span train and test. Two models
demonstrate that as well as three, so the GIN was initially not run on it.
It was added once the comparison became a figure, because a three-by-three
chart with one empty cell raises a question the omission does not deserve.
The GIN's 0.455 there sits between the two baselines, consistent with every
other protocol.


**Why three seeds rather than one**

A single scaffold split yields one number, and nothing in it distinguishes
model quality from the luck of which scaffold groups landed in test. Three
seeded splits give an average that is more trustworthy than any single run,
and a spread that says whether the result is stable. They also make the
comparison fair: every model is evaluated on the same three splits, so a
difference cannot be an artefact of one model drawing an easier test set.
Three remains a small number — it is why the forest's lead over the GIN could
not be called significant.

**Why the deterministic split was not "fixed"**

The imbalance comes from the greedy fill order: validation is filled before
test, so it receives the larger leftover scaffold groups. Filling test first
would not solve this, only reverse it — test would then receive the typical
groups and validation the isolated ones, making the reported score
flatteringly high for the wrong reason. The underlying issue is that a greedy
fill leaves the two sets at different difficulty whichever goes first.

Sound fixes would be to randomise which groups go to validation versus test,
or to build the two sets as one pool and divide it by group. The seeded
scaffold splits already do the former, which is why they are reported
alongside.

The deterministic split is left unmodified deliberately. Its only purpose is
comparability with published MoleculeNet results, and altering the fill rule
would forfeit exactly that. The behaviour is therefore documented as a
property of the standard protocol rather than patched.

**Limitations recorded**

- **Tuning asymmetry.** The baselines received a hyperparameter search; the
  network's architecture was fixed a priori with only the stopping epoch
  selected. This biases the comparison in the baselines' favour. Resolving it
  would require an architecture search the CPU budget does not allow.
- **Validation is not a reliable selection signal on the deterministic
  split**, for the structural reason above. This affects any model with a
  tunable stopping point and should be read as a property of that split, not
  of the network.
- **Three splits is too few for the statistical comparisons.** Non-significance
  here means "not demonstrated", not "no difference". Ten or more seeds would
  be needed to settle the forest-versus-GIN gap, which is future work rather
  than a conclusion.
- **No architecture search.** Hidden width, depth, learning rate and dropout
  were set once and never varied.

**Wall time:** roughly 95 minutes for all seven reproducible training runs on CPU, plus about 55 minutes of superseded runs.

---

---

## Stage 4 — Ablation: class weighting

**The question.** With 3.5% actives, a model can do well by leaning towards
"inactive". Re-weighting the rare class during training is among the first
remedies anyone reaches for in an imbalanced problem, and a reviewer who
knows the area will ask whether it was tried. This ablation changes exactly
one thing — how much a positive example counts in the loss — and holds data,
splits, model seeds and hyperparameter grids fixed.

**Implementation.** `class_weight="balanced"` for both baselines, and
`--pos-weight balanced` for the network, which computes
*n*<sub>negative</sub> / *n*<sub>positive</sub> on each split's own train set
— the same quantity scikit-learn uses. It came to 25.64 on the deterministic
split. The network's flag previously accepted only a fixed float, which would
have applied one split's ratio to all of them and made the two halves of the
ablation subtly different experiments.

**Prediction recorded before the runs:** a null result was expected. AUROC
and AUPRC are threshold-free — they depend only on the ordering of
predictions — while class weighting principally moves a decision boundary.

**Result: weighting made every model worse on every protocol.**

| Model | Protocol | Unweighted AUPRC | Weighted AUPRC | Δ |
| --- | --- | ---: | ---: | ---: |
| Random forest | deterministic | 0.171 | 0.147 | −0.024 |
| Logistic regression | deterministic | 0.142 | 0.131 | −0.011 |
| GIN | deterministic | 0.145 ± 0.035 | 0.135 ± 0.020 | −0.011 |
| Random forest | seeded | 0.395 ± 0.021 | 0.371 ± 0.034 | −0.023 |
| Logistic regression | seeded | 0.366 ± 0.024 | 0.334 ± 0.038 | −0.032 |
| GIN | seeded | 0.348 ± 0.043 | 0.325 ± 0.020 | −0.023 |

Per model, the paired tests over the three seeded splits are inconclusive
(p = 0.38, 0.10, 0.36). Pooling all nine paired comparisons — three models
across three splits — gives a clearer picture:

```
deltas   -0.049  -0.052  +0.018  -0.015  -0.040  -0.029  -0.015  +0.006  -0.060
mean     -0.026,  negative in 7 of 9
one-sample t-test   p = 0.019
Wilcoxon signed-rank p = 0.039
sign test            p = 0.180
```

The parametric and rank tests agree that the drop is real; the sign test,
which uses only the direction and discards magnitude, does not reach
significance. Reported together rather than selecting the most favourable:
the two negative deltas are small (+0.018, +0.006) while several negative
ones are large, which is exactly the pattern that separates a sign test from
the others. The honest summary is that weighting **consistently reduced**
AUPRC, by about 0.026 on average.

Early enrichment moved the same way or stayed flat — EF @ 1% fell from 17.9
to 16.6 for the forest and 18.5 to 16.6 for logistic regression on the
seeded splits, and was unchanged for the forest on the deterministic split.
No model benefited on any metric.

**Why both protocols were included**

The seeded splits are the fair-comparison protocol and carry the headline
numbers. The deterministic split was included here for a specific reason: its
test set has the rarest actives at 2.2%, so if class weighting helps
anywhere, it should help most there. Running the ablation only where it was
convenient would have left the obvious objection unanswered. It hurt there
too, which strengthens the finding. It remains the secondary, pessimistic
case, for the fill-order reason recorded in Stage 3.

**Why 25.6, and whether a milder weight would do better**

The value is not tuned. It is the train set's negative-to-positive ratio —
the "fully balanced" setting and the standard default that
`class_weight="balanced"` supplies. It was chosen because it is what a
reader would assume was tried, not because it is optimal.

A milder weight (2, or 5) is the obvious next experiment and is genuinely
open. The evidence gives a weak steer rather than an answer: every
full-strength result was worse than none, which is consistent with the
optimum sitting at or near a weight of 1. A mild weight could land slightly
above, slightly below, or level with no weighting, and only a sweep would
settle it. The cost is the obstacle — the network runs dominate, so even two
extra weight values would add roughly an hour of CPU.

**Why weighting hurts here**

The prediction was that weighting would do nothing. It did something, in the
wrong direction, and the reason is instructive. Up-weighting positives
twenty-six-fold makes the model pay heavily for missing any active,
including the ones that are mislabelled or structurally unlike every other
active. With roughly 1,200 training positives drawn from a noisy
single-run assay, a meaningful share are unreliable. Weighting forces the
model to contort its decision surface to accommodate them, which costs more
in ranking quality than the extra sensitivity gains.

This also explains the direction of the earlier hyperparameter selections:
the strongest available L2 penalty won on every split in Stage 2. Both
findings point the same way — on this dataset the binding constraint is
noise and scarcity of positives, not insufficient attention to them.

Mechanistically this sits in the overfitting family: the model is bending
its decision surface around individual training examples at the cost of
generalisation. It differs from textbook overfitting in its cause — the
driver is the loss weighting rather than excess model capacity.

**This explanation is not tested.** It is the most plausible reading of the
result and it agrees with the Stage 2 regularisation evidence, but no
experiment here isolates label noise as the mechanism. Testing it would mean
something like measuring whether the weighted models' new errors concentrate
on actives that are structurally isolated from all other actives. Stated as
an interpretation, not a finding.

**What this licenses**

The ablation does not show that class weighting is a bad idea in general.
It shows that on this dataset, with these models and threshold-free ranking
metrics, it does not help and mildly hurts. Had precision at a fixed
operating threshold been the target, the conclusion could differ, because
that is the quantity weighting actually manipulates.

**Limitations**

- Three seeded splits remain few. The pooled tests borrow strength across
  models, which is only legitimate because the question asked is about
  weighting in general rather than about any single model.
- Only one weighting scheme was tested — the balanced ratio. Intermediate
  values (say 5 or 10 rather than 25.6) were not swept, and a milder weight
  might be neutral rather than harmful. The supportable claim is therefore
  that *full class balancing* lowered AUPRC for every model on both scaffold
  protocols — not that class weighting is unhelpful on this dataset in
  general.
- No resampling comparison. Undersampling the majority or SMOTE-style
  oversampling are the other standard responses to imbalance and were not
  tried.

---

## Stage 4 — Error analysis

On the deterministic scaffold split, using the unweighted predictions.
Similarity is Tanimoto over the same Morgan fingerprints the baselines use.

**1. Performance collapses to chance on unfamiliar chemistry**

Test molecules were split into quartiles by their similarity to the nearest
*any* training molecule, and AUPRC recomputed within each quartile.

| Quartile | n | actives | positive rate | Forest | LogReg | GIN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most isolated | 1092 | 22 | 2.0% | 0.044 | 0.017 | 0.020 |
| Q2 | 988 | 19 | 1.9% | 0.115 | 0.099 | 0.131 |
| Q3 | 1011 | 20 | 2.0% | 0.138 | 0.196 | 0.181 |
| Most similar | 1021 | 30 | 2.9% | 0.355 | 0.275 | 0.362 |

In the most isolated quartile every model is at or below its chance level of
2.0% — logistic regression is *below* it. In the most similar quartile all
three reach ten to twelve times chance. The headline numbers are an average
over a range running from no signal to substantial signal.

The honest reading: **these models do not generalise to unfamiliar chemistry
at all.** They interpolate among structures resembling their training set.
That is a sharper and more useful statement than "AUPRC 0.17 on a scaffold
split", and it is invisible in any aggregate metric.

The same pattern appears from the other direction. Test actives whose
nearest *training active* is similar sit at the 86th percentile of the
forest's ranking on average; isolated ones sit at the 42nd — indistinguishable
from random placement.

**2. Confident false positives look like training actives**

| Model | Error type | Mean similarity to nearest train molecule |
| --- | --- | ---: |
| Forest | false positive | 0.696 |
| Forest | false negative | 0.448 |
| LogReg | false positive | 0.636 |
| LogReg | false negative | 0.514 |
| GIN | false positive | 0.612 |
| GIN | false negative | 0.399 |
| — | whole test set | 0.431 |

The confident false positives are markedly *more* similar to the training
set than the average test molecule, and the confident false negatives are
less so. The models fail in a specific, interpretable way: they are
confidently wrong about molecules closely resembling known actives but
inactive in the assay — the classic activity-cliff case, where a small
structural change abolishes activity — and they miss actives that resemble
nothing they were trained on. Per-molecule detail in
`results/error_confident_mistakes.csv`.

**3. The Stage 4 interpretation was wrong**

The Stage 4 entry offers an interpretation for why class weighting hurt:
that up-weighting forces the model to accommodate noisy or structurally
isolated actives at a cost to ranking. It is recorded there as an
interpretation, not a finding. This tests it, by comparing each test active's
percentile under the unweighted and weighted GIN.

If the interpretation held, weighting should *damage* the ranking of
isolated actives relative to those with a close training analogue. The
opposite happened.

| Test actives | n | Unweighted percentile | Weighted | Shift |
| --- | ---: | ---: | ---: | ---: |
| Isolated from train actives | 45 | 0.419 | 0.496 | **+0.077** |
| Close to a train active | 46 | 0.865 | 0.859 | −0.006 |

```
difference in shift      t = 1.71,  p = 0.091
spearman(similarity, shift)  rho = -0.117,  p = 0.269
```

Weighting *raised* isolated actives in the ranking by about 8 percentile
points and left well-connected ones unchanged, which is the naive expected
effect of paying more attention to hard positives. Neither comparison
reaches significance, so the correct statement is that **the proposed
mechanism is not supported.**

Why AUPRC still fell is then a different question. The likely explanation is
that AUPRC is dominated by the top of the ranking: lifting isolated actives
from the 42nd to the 50th percentile adds nothing to precision at low recall,
while whatever reordering accompanies it disturbs the top of the list, where
AUPRC is decided. This is a new interpretation and is **also untested**; it
predicts that weighting should damage precision most in the first few percent
of the ranking, which the EF @ 1% drop (17.9 to 16.6 on the seeded splits) is
consistent with but does not establish.

The Stage 4 entry's interpretation should be read as superseded by this
section. It is left in place rather than edited away, since the sequence —
plausible mechanism proposed, then tested, then not supported — is the part
worth keeping.

**Limitations**

- One split and one similarity metric. Tanimoto over Morgan fingerprints is
  the natural choice given the baselines use those features, but it defines
  "unfamiliar" in the baselines' own terms, which mildly favours them in the
  quartile analysis.
- Quartile AUPRC is computed on 19 to 30 actives per bucket, so the
  individual values are noisy. The monotone trend across four buckets and
  three models is the finding, not any single cell.
- The isolation test uses the GIN only, since it is the model with weighted
  and unweighted predictions saved per seed.

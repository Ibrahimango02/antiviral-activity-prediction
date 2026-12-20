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

> **⚠ Every GIN number below this line is superseded and must not be quoted.**
>
> The training runs that produced them were not reproducible. Re-running the
> identical command with identical seeds gave different results:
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
> cannot prevent this, which is why the seeding looked correct on inspection.
>
> **Why a rounding difference moved the headline by 28%.** Early stopping
> selects the epoch with the best validation AUPRC. That curve is noisy and
> nearly flat near its peak, so a difference far below any meaningful
> tolerance flips which epoch wins — 34 against 19. The selected models are
> genuinely different, and on this split their test scores differ a lot. This
> is the validation-instability finding recorded below, now with a measured
> mechanism rather than an inference.
>
> **Fix.** `torch.use_deterministic_algorithms(True)` plus seeding Python's
> `random`, both in `set_seed`. Verified: two consecutive runs are now
> byte-identical across every logged column.
>
> **How it was caught.** Only by accident. Saving per-molecule predictions for
> the precision-recall figure required re-running the same command, and the
> numbers moved. Had predictions been saved on the first run, this would not
> have surfaced. Recorded because the near-miss is the lesson: a result that
> is never recomputed is never checked.
>
> **Scope.** GIN results only. The baselines are unaffected — scikit-learn's
> seeding is sound, and every baseline number reproduced exactly on re-run.
>
> Replacement numbers are pending a full re-run of all GIN experiments.

**Branch:** `stage-3/graph-neural-network`

**What was done**

- `src/graph.py` — molecules as graphs: atoms as nodes, bonds as edges in both
  directions, with PyG-style batching (several graphs concatenated into one
  disconnected graph plus a `batch` vector).
- `src/gnn.py` — a GINE-style message-passing network in plain PyTorch.
- `scripts/run_gnn.py` — training with early stopping on validation AUPRC.
- `tests/test_graph.py` — 16 further tests (75 in total).

**Architecture**

```
atom features (45) -> Linear -> 64
  x3:  h_v <- MLP( (1 + eps) * h_v + SUM_u ReLU(h_u + e_uv) )   + residual
mean-pool and sum-pool -> concatenate (128) -> MLP -> 1 logit
63,684 parameters
```

Atom features (45 dims): element one-hot over 23 elements plus an "other"
slot, heavy-atom degree, formal charge, attached hydrogens, aromaticity, ring
membership. Bond features (7 dims): bond type one-hot plus other, conjugation,
ring membership.

**Why these choices**

| Choice | Reason |
| --- | --- |
| Plain PyTorch, no PyTorch Geometric | PyG needs matching `torch-scatter` / `torch-sparse` builds that routinely fail on CPU-only Windows. Message passing here is one `index_add_`; the dependency bought nothing and risked an unreproducible environment. |
| Sum aggregation (GIN), not mean (GCN) | Mean aggregation cannot distinguish an atom with two identical neighbours from one with a single neighbour — the average is identical. A sum can. Chemically that is a carbon bearing one methyl group versus two. GIN is provably as expressive as the Weisfeiler–Lehman isomorphism test. Asserted directly by `test_sum_aggregation_distinguishes_duplicate_neighbours`. |
| An MLP after aggregation, not a single linear layer | The expressiveness result requires the function applied to the aggregated vector to be injective; one linear layer is not. |
| Learnable `eps` | Scales an atom's own representation against its neighbours', rather than fixing that balance by hand. |
| Bond features added to the neighbour's message (GINE) | Without this the model sees only *that* two atoms are bonded, never *how*. Bond type, conjugation and ring membership would otherwise be invisible. |
| Residual connections | Three rounds of neighbourhood mixing drive atom representations toward each other (over-smoothing). Adding the input back preserves what distinguished each atom. |
| Mean **and** sum pooling, concatenated | The mean describes the average local environment; the sum carries molecule size and total motif counts. Either alone discards something relevant. |
| 3 layers | Reaches three bonds out, roughly comparable to the fingerprint's radius 2 — so the comparison is between *learned* and *fixed* features of similar scope, not between different receptive fields. |
| Hard-coded element vocabulary | Deriving the element list from the dataset would let test molecules influence the input encoding — mild transductive leakage, trivially avoidable. Out-of-vocabulary atoms land in an explicit "other" slot and are counted (497 atoms), never silently encoded as all-zeros, which would be indistinguishable from "no information". |
| Best epoch restored, not last | Otherwise early stopping only stops late and never recovers the best model. |

**Graph diagnostics**

```
graphs                : 41,120
atom feature dim      : 45     bond feature dim: 7
mean atoms per graph  : 25.5   max: 222
mean directed edges   : 54.9
single-atom graphs    : 0
out-of-vocabulary atoms: 497
build time            : 15 s
epoch time            : ~13 s on CPU (10 threads)
```

**Representation contrast with stage 2**

| | Fingerprint baseline | Graph network |
| --- | --- | --- |
| Input | 2048 fixed bits | The molecular graph |
| Features | Hand-designed, task-independent | Learned from this dataset's labels |
| Fragment scope | Fixed radius 2 | Set by layer count, weights learned |
| Hash collisions | Yes | None |
| Capacity | 300 trees | 63,684 weights |

The trade-off: the network can in principle find patterns no fixed
fingerprint encodes, but must learn them from roughly 1,200 active molecules —
a small number against 63,684 parameters.

**Limitation to state plainly — an asymmetry in tuning effort**

The baseline received a small hyperparameter search (two forest
configurations, three regularisation strengths, selected on validation). The
network's architecture was fixed a priori and only the stopping epoch is
selected on validation. This is forced by the CPU budget and it **biases the
comparison in the baseline's favour**. It is recorded here and in the script's
docstring rather than resolved by quietly tuning the network harder, which
would make any win unreportable.

**Why these three models — a ladder of complexity**

| Model | What it establishes |
| --- | --- |
| Logistic regression | The floor. How far a purely linear function of fragment presence can go. Fast, interpretable, no interactions. |
| Random forest | The strong classical baseline. Handles thousands of binary features, captures interactions between fragments, and is famously hard to beat on small, noisy chemistry datasets. |
| GIN | The modern approach. Reads the molecular graph rather than a hashed summary and learns its own features. |

The logic is that the added complexity has to earn its place. If the graph
network cannot beat the two cheap models, the finding is that the complexity
does not pay off on this data — which is a legitimate result, not a failure.

**Results — deterministic split, 3 model seeds**

A first run capped at 30 epochs was discarded as the headline because two of
three seeds were still improving when the cap stopped them: training was
ended by the budget, not by early stopping. The cap was raised to 60 with
patience 8, after which all three seeds stopped on their own (42, 29, 54
epochs).

| Seed | Best epoch | Validation AUPRC | Test AUROC | Test AUPRC |
| --- | ---: | ---: | ---: | ---: |
| 0 | 34 | 0.359 | 0.648 | 0.082 |
| 1 | 21 | 0.335 | 0.667 | 0.153 |
| 2 | 46 | 0.388 | 0.619 | 0.157 |
| **Mean** | | | **0.645 ± 0.024** | **0.131 ± 0.042** |

**Training longer improved validation and degraded test.** Across all six
runs of both budgets, the correlation between validation AUPRC and test AUPRC
is **−0.19** — validation carries essentially no information about test on
this split.

```
validation AUPRC   0.320  0.335  0.347  0.359  0.335  0.388
test AUPRC         0.150  0.158  0.120  0.082  0.153  0.157
```

The cause is structural. In the deterministic split, validation is filled
*before* test, so validation receives the larger leftover scaffold groups and
test receives the most isolated chemistry. The two sets are drawn from
measurably different distributions (positive rates 2.85% and 2.21%). Early
stopping optimises for validation, and a longer budget optimises harder,
drifting further from what test rewards.

The baselines were less exposed to this because their hyperparameter grid was
coarse — the two forest configurations scored 0.4165 and 0.4178 on
validation, so a wrong choice cost almost nothing. The network selects among
40+ epochs and the choice matters greatly.

**Results — seeded scaffold splits, paired across all models**

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.802 ± 0.035 | **0.395 ± 0.021** | 17.9 |
| Logistic regression | 0.786 ± 0.003 | 0.366 ± 0.024 | 18.5 |
| GIN | 0.773 ± 0.004 | 0.322 ± 0.025 | 18.1 |

Paired t-tests over the three splits (same splits for every model):

| Comparison | Metric | Mean difference | t | p |
| --- | --- | ---: | ---: | ---: |
| Forest − GIN | AUPRC | +0.073 | 2.75 | 0.110 |
| Forest − GIN | AUROC | +0.029 | 1.47 | 0.279 |
| Forest − GIN | EF @ 1% | −0.23 | −0.19 | 0.865 |
| LogReg − GIN | AUPRC | +0.044 | 5.30 | **0.034** |
| LogReg − GIN | AUROC | +0.012 | 2.79 | 0.108 |
| LogReg − GIN | EF @ 1% | +0.40 | 0.26 | 0.821 |

**Findings**

1. **The graph network does not outperform the fingerprint baselines.** It
   ranks last on both AUROC and AUPRC on every split family tested.

2. **The forest's apparent lead over the GNN is not statistically
   significant** at three splits (AUPRC p = 0.110). The per-split differences
   are 0.125, 0.049 and 0.044 — one large and two small, the pattern that
   defeats a paired test at n = 3. The gap is not claimed on this evidence.

3. **Logistic regression beats the GNN significantly** (p = 0.034) while the
   forest does not, because the logistic differences are tightly consistent
   (0.048, 0.028, 0.055) while the forest's vary. A paired test rewards
   consistency, not magnitude. Worth stating explicitly, since the opposite
   conclusion would be drawn from the means alone.

4. **On early enrichment all three models are indistinguishable** (17.9,
   18.5, 18.1; p = 0.87 and 0.82). EF @ 1% is the metric that maps to
   practice — which compounds get sent to the lab. On the measure a chemist
   would act on, a hand-designed fingerprint and a learned graph network
   perform identically. The network's deficit lies in ordering the middle and
   tail of the ranking, which nobody tests.

5. **The epoch at which the network peaked varied enormously** across splits:
   3, 31 and 43. Same architecture, same data, different held-out chemistry.
   Consistent with optimising from roughly 1,100 training actives.

The layered conclusion — not significantly worse than the forest, significantly
worse than logistic regression, equivalent on early enrichment — is more
defensible than either "the GNN lost" or "the GNN won", and follows directly
from the numbers.

**The two split protocols side by side**

Deterministic scaffold split (every test molecule a unique scaffold, 91 actives):

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.657 | **0.171** | 17.6 |
| Logistic regression | 0.629 | 0.142 | 16.5 |
| GIN | 0.645 ± 0.024 | 0.131 ± 0.042 | 14.3 |

Seeded scaffold splits (three splits, averaged):

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.802 ± 0.035 | **0.395 ± 0.021** | 17.9 |
| Logistic regression | 0.786 ± 0.003 | 0.366 ± 0.024 | 18.5 |
| GIN | 0.773 ± 0.004 | 0.322 ± 0.025 | 18.1 |

Identical models, code and molecules. The only difference is how the held-out
set was chosen, and AUPRC roughly doubles.

![Test AUPRC for all three models across the three split protocols. Scores
fall from roughly 0.45-0.50 on the random split to 0.13-0.17 on the
deterministic scaffold split, against a chance level of
3.5%.](figures/auprc-by-split.svg)

Three observations:

- **The ranking is stable across both protocols** — forest, logistic
  regression, GIN, on both AUROC and AUPRC. The size of the gaps changes; the
  order does not. A ranking that flipped between protocols would suggest
  something was wrong.
- **EF @ 1% barely moves** (14–18 against 18–19) while AUPRC halves. The
  models remain roughly as good at placing a handful of true actives at the
  very top; what the harder split destroys is their ability to order
  everything below that. For a screening use case this is the more forgiving
  reading.
- **Error bars are present on only one row of the first table.** The baseline
  rows are single runs: one fixed split, one model seed, so there is nothing
  to average. The GIN row averages three model seeds. The baselines were not
  re-run with multiple seeds because a 300-tree forest is already an average
  over many randomised trees and varies little, but this is an inconsistency
  in presentation and is stated rather than left for a reader to assume the
  omission is accidental.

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

**Wall time:** roughly 55 minutes for all six training runs on CPU.

---

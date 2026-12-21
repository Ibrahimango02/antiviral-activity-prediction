# Antiviral Activity Prediction: GNNs vs. Fingerprints under Scaffold Splits

Benchmarking molecular fingerprint baselines against a graph neural network
on the MoleculeNet HIV dataset, under scaffold splitting, with uncertainty
estimates and a per-molecule error analysis.

**Headline result.** Under a leakage-safe scaffold split, a graph neural
network does not outperform Morgan fingerprint baselines: AUPRC 0.348 ± 0.043
against 0.395 ± 0.021 for a random forest and 0.366 ± 0.024 for logistic
regression, with no pairwise difference statistically significant. The choice
of split protocol moves the reported number roughly three times further than
the choice of model does.

---

## 1. Motivation

Identifying small molecules active against a virus is the entry point to
antiviral drug discovery. Experimental screening is slow and expensive, so a
model that ranks a compound library by predicted activity has obvious value —
provided the reported performance survives contact with chemistry the model
has not seen.

That proviso is the subject of this project. Molecules arrive in structural
families, and a randomly partitioned test set places close relatives of
training molecules on both sides of the split. A model can then score well by
recognising a family rather than learning transferable structure–activity
relationships, which inflates benchmark numbers without improving prospective
performance.

This project therefore has two aims:

1. Quantify how much a leakage-prone split inflates reported performance.
2. Determine whether a graph neural network, which learns its own molecular
   representation, outperforms a hand-designed fingerprint under an honest
   split.

A per-molecule error analysis then examines where within the test set that
performance originates.

```mermaid
flowchart TD
    A["HIV.csv<br/>41,127 molecules"] --> B["Clean<br/>canonicalise, drop 7 unparseable"]
    B --> C["Assign Murcko scaffold<br/>20,663 unique skeletons"]
    C --> D["Scaffold split<br/>80 / 10 / 10"]
    D --> E["train<br/>32,896"]
    D --> F["valid<br/>4,112"]
    D --> G["test<br/>4,112"]
    E --> H["Morgan fingerprint<br/>radius 2, 2048 bits"]
    F --> H
    G --> H
    H --> I["Random forest"]
    H --> J["Logistic regression"]
    E --> K["Molecular graph<br/>atoms and bonds"]
    F --> K
    G --> K
    K --> L["Graph neural network"]
    I --> M["AUROC, AUPRC, EF"]
    J --> M
    L --> M

    style G fill:#FAEEDA,stroke:#854F0B,color:#1F1F1F
    style M fill:#E1F5EE,stroke:#0F6E56,color:#1F1F1F
```

Validation selects hyperparameters and the stopping epoch. The test set is
scored once per configuration and never used to select anything.

---

## 2. Data

NCI Developmental Therapeutics Program AIDS antiviral screen, distributed as
a MoleculeNet benchmark. Each record is a SMILES string with a binary label
for inhibition of HIV replication.

```
raw rows                      41,127
dropped, unparseable SMILES         7   (metal coordination complexes)
dropped, duplicate structures       0   (checked, not assumed)
final                          41,120   → 1,443 active (3.51%)

unique Murcko scaffolds        20,663   → 15,881 singletons (77%)
largest scaffold group          2,090   (benzene)
acyclic molecules               1,582
```

**Target leakage removed.** The raw file carries an `activity` column holding
the original three-way laboratory call (CI / CM / CA), from which the binary
label is a deterministic recoding. Retained as a feature it would allow a
model to read the answer from its own input. It is dropped during loading.

**Acyclic molecules.** RDKit returns an empty scaffold string for a molecule
with no rings. Left as-is, all 1,582 such molecules would share a single
scaffold key and be forced into one split partition despite having no
chemical relationship beyond the absence of rings. Each is assigned a unique
key instead, raising the scaffold count from 19,082 to 20,663.

---

## 3. Experimental design

Three partitioning protocols, all 80/10/10, all computed once and written to
disk so that every model is evaluated on identical splits.

| Protocol | Construction | Role |
| --- | --- | --- |
| Random | Molecules assigned at random | Leakage control — establishes the inflation attributable to structural leakage |
| Scaffold, seeded | Scaffold groups shuffled under a seed, then packed | Primary protocol; three seeds give error bars |
| Scaffold, deterministic | Groups sorted largest-first, then packed greedily | MoleculeNet convention; stress test |

Scaffold splitting assigns every molecule its Bemis–Murcko scaffold — the
ring systems and connecting bonds that remain after side chains are stripped
— and guarantees that no scaffold appears in more than one partition.

```mermaid
flowchart LR
    subgraph RS["Random split — leaks"]
        direction TB
        RT["train<br/>mol 1 (skeleton A)<br/>mol 3 (skeleton B)"]
        RE["test<br/>mol 2 (skeleton A)<br/>mol 4 (skeleton B)"]
    end
    subgraph SS["Scaffold split — clean"]
        direction TB
        ST["train<br/>mol 1, mol 2<br/>(both skeleton A)"]
        SE["test<br/>mol 3, mol 4<br/>(both skeleton B)"]
    end

    style RE fill:#FCEBEB,stroke:#A32D2D,color:#1F1F1F
    style SE fill:#E1F5EE,stroke:#0F6E56,color:#1F1F1F
```

Four molecules, split two ways: 1 and 2 share a core skeleton, 3 and 4 share
a different one. Under random assignment every test molecule has a close
relative in training, so a model can score well by recognising the family.

The scaffold is used only to decide partition membership; the models' input
features are fragments, which are a different and much finer object:

```mermaid
flowchart TD
    M["Aspirin<br/>CC(=O)Oc1ccccc1C(=O)O"]
    M --> S["Scaffold<br/>c1ccccc1<br/>(one label per molecule)"]
    M --> F["Fragments<br/>dozens per molecule"]
    S --> SU["Used for: deciding<br/>which split a molecule goes to"]
    F --> FU["Used for: the model's<br/>input features"]

    style S fill:#FAECE7,stroke:#993C1D,color:#1F1F1F
    style F fill:#EEEDFE,stroke:#534AB7,color:#1F1F1F
```

Two molecules can carry different scaffolds and still share many fragments,
which is why a scaffold split reduces cross-boundary similarity without
eliminating it.

Stereochemistry is excluded from the scaffold key (`includeChirality=False`).
Including it would permit a molecule and its own enantiomer to land on
opposite sides of the split, which is precisely the leakage the protocol
exists to prevent.

**Deterministic split composition**

| Partition | Molecules | Actives | Positive rate | Scaffolds |
| --- | ---: | ---: | ---: | ---: |
| train | 32,896 | 1,235 | 3.75% | 12,439 |
| valid | 4,112 | 117 | 2.85% | 4,112 |
| test | 4,112 | 91 | 2.21% | 4,112 |

Validation and test contain 4,112 scaffolds for 4,112 molecules: every
held-out molecule is a unique scaffold. The largest-first packing sends every
sizeable family to training, leaving only singletons. This is the hardest
honest slice of the data.

Across the three seeded splits the number of test actives ranges from 141 to
196 — a 39% swing in the quantity every metric is estimated from, and the
reason uncertainty is reported from multiple splits rather than a single run.

### Verification

75 tests, of which the following carry the experimental argument:

| Test | Guarantee |
| --- | --- |
| `test_no_scaffold_in_more_than_one_split` | The central leakage guarantee, on all four splits |
| `test_no_molecule_in_more_than_one_split` | Asserted separately; an indexing error would pass a scaffold-only check |
| `test_split_is_a_partition` | Nothing dropped, nothing duplicated |
| `test_split_order_does_not_depend_on_row_order` | Splits do not depend on input row order |
| `test_random_split_leaks_scaffolds` | Control: asserts the random split *does* leak, confirming the comparison measures a real effect |
| `test_collate_offsets_node_indices...` | Every edge in a batched graph joins atoms of the same molecule |

---

## 4. Methods

Three models spanning a deliberate range of complexity, so that added
sophistication must demonstrate its value.

| Model | Representation | Interactions | Parameters |
| --- | --- | --- | ---: |
| Logistic regression | Morgan fingerprint, 2048 bits | None — each bit contributes independently | 2,048 |
| Random forest | Morgan fingerprint, 2048 bits | Yes — tree paths condition one fragment on another | 300 trees |
| GIN | Molecular graph | Learned | 63,684 |

**Fingerprints.** Morgan / ECFP4, radius 2, 2048 bits, binary. Radius 2
captures fragments roughly the size of a functional group with its immediate
environment: large enough to be chemically meaningful, small enough to recur
across different molecules, which is what permits generalisation.

```
mean bits set per molecule   39.3  (density 1.9%)
always-zero bits                0
```

![Morgan fingerprint construction](docs/figures/morgan-fingerprint.svg)

Each atom's neighbourhood out to two bonds is hashed to an index in a
2048-slot vector. Two consequences bear on interpretation: different
fragments can collide on the same bit, so a set bit means "some fragment
hashed here"; and the transform is not invertible, so individual bits are not
interpretable chemical features.

**Graph neural network.** A Graph Isomorphism Network with edge features
(GINE), implemented directly in PyTorch:

```
h_v ← MLP( (1 + ε)·h_v + Σ_u ReLU(h_u + e_uv) )
```

3 layers, hidden dimension 64, dropout 0.2, residual connections, mean+sum
pooling, Adam at 1e-3, batch size 128. Atom features are 45-dimensional over
23 elements plus a catch-all; bond features are 7-dimensional.

![Message passing: an atom's receptive field after zero, one and two layers](docs/figures/message-passing.svg)

Each layer extends an atom's receptive field by one bond, so the layer count
determines how far an atom can see. Three layers is comparable in reach to
the fingerprint's radius 2, with learned rather than fixed features.

```mermaid
flowchart TD
    X["Atom features<br/>45 numbers per atom"] --> ENC["Linear encoder<br/>45 to 64"]
    ENC --> MP["Message passing x3"]
    E["Bond features<br/>7 numbers per bond"] --> MP
    MP --> P1["Mean pooling<br/>average local environment"]
    MP --> P2["Sum pooling<br/>size and motif counts"]
    P1 --> CAT["Concatenate<br/>128 numbers per molecule"]
    P2 --> CAT
    CAT --> HEAD["Classifier MLP"]
    HEAD --> OUT["One probability<br/>of activity"]

    style OUT fill:#E1F5EE,stroke:#0F6E56,color:#1F1F1F
```

Two design points. The bond embedding is added to the neighbour's
representation before the non-linearity, so the model sees *how* two atoms
are bonded rather than only *that* they are. Aggregation is a sum rather than
a mean: a mean cannot distinguish an atom with two identical neighbours from
one with a single neighbour, which is the Graph Isomorphism Network choice
and the source of its Weisfeiler–Lehman expressiveness guarantee.

PyTorch Geometric was not used: it requires matching `torch-scatter` and
`torch-sparse` builds that do not install reliably on CPU-only Windows. Graph
batching — concatenating molecules into one disconnected graph with offset
node indices — is therefore implemented and tested directly.

**Model selection.** Hyperparameters and the stopping epoch are chosen on
validation AUPRC alone. The test set is scored once per configuration and is
never used for selection. There is no refit on train+validation after
selection, which keeps the training data disjoint from the data used to
choose the configuration.

---

## 5. Evaluation

| Metric | Question | Chance level |
| --- | --- | --- |
| AUROC | Over all (active, inactive) pairs, how often does the active score higher? | 0.500, independent of class balance |
| AUPRC | How well is precision sustained as recall increases? Sensitive to the top of the ranking. | The test set's positive rate (2.2–3.3% here) |
| EF @ 1% | How many times more actives does the top 1% contain than a random 1%? | 1.0 |

Accuracy is excluded: predicting "inactive" for every molecule scores 96.5%
and produces no usable ranking.

AUPRC is the headline metric. Chance AUPRC varies with the positive rate, so
every AUPRC figure is reported against its own baseline rather than as an
absolute.

---

## 6. Results

### 6.1 Structural leakage inflates performance by roughly 3×

![Test AUPRC for all three models across the three split protocols](docs/figures/auprc-by-split.svg)

| Model | Random split | Scaffold, seeded | Scaffold, deterministic |
| --- | ---: | ---: | ---: |
| Random forest | 0.495 | 0.395 ± 0.021 | 0.171 |
| Logistic regression | 0.446 | 0.366 ± 0.024 | 0.142 |
| GIN | 0.455 | 0.348 ± 0.043 | 0.145 ± 0.035 |
| *chance* | *3.3%* | *3.9%* | *2.2%* |

Identical models, identical code, identical molecules. Only the partitioning
changes, and AUPRC falls by a factor of 2.9 to 3.1. Reporting the random-split
figure would have presented a strong-looking result that is substantially an
artefact of close relatives spanning the split.

The two scaffold protocols are themselves not interchangeable (0.395 against
0.171). Both enforce the same guarantee; the deterministic variant is
strictly harder because it reserves every large family for training. Both are
reported.

### 6.2 No model is statistically distinguishable from any other

Paired across the three seeded scaffold splits:

| Model | AUROC | AUPRC | EF @ 1% |
| --- | ---: | ---: | ---: |
| Random forest | 0.802 ± 0.035 | 0.395 ± 0.021 | 17.9 |
| Logistic regression | 0.786 ± 0.003 | 0.366 ± 0.024 | 18.5 |
| GIN | 0.781 ± 0.015 | 0.348 ± 0.043 | 18.0 |

| Comparison | Metric | Difference | t | p |
| --- | --- | ---: | ---: | ---: |
| Forest − GIN | AUPRC | +0.046 | 1.30 | 0.324 |
| Forest − GIN | AUROC | +0.021 | 1.16 | 0.367 |
| Forest − GIN | EF @ 1% | −0.10 | −0.13 | 0.912 |
| LogReg − GIN | AUPRC | +0.017 | 1.28 | 0.330 |
| LogReg − GIN | AUROC | +0.005 | 0.58 | 0.620 |
| LogReg − GIN | EF @ 1% | +0.53 | 0.94 | 0.444 |

The random forest ranks highest on all three protocols, and no pairwise
difference reaches significance at three splits. Two observations limit what
the ranking licenses: the three protocols partition the same 41,120
molecules, so the results are not independent; and with three models, one
model topping all three protocols occurs about one time in nine under chance
ordering.

The supported statement is that **the graph network does not outperform the
fingerprint baselines**, and that a learned molecular representation buys
nothing measurable over a hashed fingerprint at this data scale.

A concrete illustration of why the significance caveat is not pedantry: the
GIN and logistic regression exchange places between the two scaffold
protocols (0.348 against 0.366 seeded; 0.145 against 0.142 deterministic).
Their relative order is not a finding.

### 6.3 Mediocre AUROC coexists with strong early enrichment

On the deterministic split the forest achieves AUROC 0.657 while its top 1%
of the ranking contains 17.6× more actives than a random 1%. AUROC averages
across the whole ranking, where the mass of inactives is ordered poorly; a
screening campaign only tests the top slice. Notably, EF @ 1% is nearly
constant across protocols (13–18 against 18–19) while AUPRC triples — the
harder split degrades the ordering below the top of the list, not the top
itself.

![Precision-recall curves under both scaffold protocols](docs/figures/precision-recall.svg)

Both panels fall steeply. These models are instruments for selecting a
shortlist, not for recovering a complete set of actives.

---

## 7. Ablation: class weighting

With 3.5% positives, re-weighting the minority class is a standard first
remedy. The ablation changes exactly one factor — the weight on a positive
example in the loss — holding data, splits, seeds and grids fixed.
`class_weight="balanced"` for the baselines and an equivalent per-split
positive weight (25.64 on the deterministic split) for the network.

| Model | Protocol | Unweighted | Weighted | Δ |
| --- | --- | ---: | ---: | ---: |
| Random forest | deterministic | 0.171 | 0.147 | −0.024 |
| Logistic regression | deterministic | 0.142 | 0.131 | −0.011 |
| GIN | deterministic | 0.145 | 0.135 | −0.011 |
| Random forest | seeded | 0.395 | 0.371 | −0.023 |
| Logistic regression | seeded | 0.366 | 0.334 | −0.032 |
| GIN | seeded | 0.348 | 0.325 | −0.023 |

Weighting reduced AUPRC for every model on both protocols, by 0.026 on
average. Per-model paired tests are inconclusive (p = 0.38, 0.10, 0.36);
pooling all nine paired comparisons gives one-sample t p = 0.019 and Wilcoxon
p = 0.039, against a sign test at p = 0.180. All three are reported: the two
positive deltas are small while several negative ones are large, which is
exactly the pattern that separates a sign test from tests that use magnitude.

Early enrichment moved in the same direction or not at all (EF @ 1% from 17.9
to 16.6 for the forest, 18.5 to 16.6 for logistic regression on the seeded
splits).

The supportable claim is narrow: **full class balancing lowered AUPRC for
every model on both scaffold protocols.** Only the balanced ratio was tested;
milder weights were not swept and remain open. AUROC and AUPRC are
threshold-free while class weighting principally relocates a decision
boundary, so a null result was the stated prior expectation.

---

## 8. Error analysis

Conducted on the deterministic split with unweighted predictions. Similarity
is Tanimoto over the same Morgan fingerprints the baselines consume.

### 8.1 Performance collapses to chance on unfamiliar chemistry

Test molecules grouped into quartiles by similarity to their nearest training
molecule, with AUPRC recomputed within each quartile:

| Quartile | n | Actives | Chance | Forest | LogReg | GIN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most isolated | 1,092 | 22 | 2.0% | 0.044 | 0.017 | 0.020 |
| Q2 | 988 | 19 | 1.9% | 0.115 | 0.099 | 0.131 |
| Q3 | 1,011 | 20 | 2.0% | 0.138 | 0.196 | 0.181 |
| Most similar | 1,021 | 30 | 2.9% | 0.355 | 0.275 | 0.362 |

In the most isolated quartile every model performs at or below its chance
level; logistic regression falls below it. In the most similar quartile all
three reach ten to twelve times chance.

The same structure appears from the opposite direction: test actives whose
nearest *training active* is similar occupy the 86th percentile of the
forest's ranking on average, while isolated actives occupy the 42nd —
indistinguishable from random placement.

The aggregate AUPRC of 0.17 is therefore an average over a range running
from no signal to substantial signal.
These models interpolate among chemistry resembling their training set; they
do not extrapolate beyond it. Since prospective screening is precisely the
extrapolation case, the practical implication is that performance should be
reported conditional on similarity to the training set, not as a single
figure.

### 8.2 Confident errors are interpretable

| Model | Error type | Mean similarity to nearest training molecule |
| --- | --- | ---: |
| Random forest | false positive | 0.696 |
| Random forest | false negative | 0.448 |
| Logistic regression | false positive | 0.636 |
| Logistic regression | false negative | 0.514 |
| GIN | false positive | 0.612 |
| GIN | false negative | 0.399 |
| — | *whole test set* | *0.431* |

Confident false positives are markedly more similar to the training set than
the average test molecule; confident false negatives are less so. The failure
mode is specific: the models are confidently wrong about close analogues of
known actives that the assay recorded as inactive — the activity-cliff case,
where a minor structural change abolishes activity — and blind to actives
resembling nothing in training. Per-molecule detail in
`results/error_confident_mistakes.csv`.

### 8.3 A proposed mechanism, tested and not supported

The ablation result prompted an interpretation: that up-weighting forces the
model to accommodate noisy or structurally isolated actives at a cost to
overall ranking. Comparing each test active's percentile under the weighted
and unweighted GIN tests it directly.

| Test actives | n | Unweighted | Weighted | Shift |
| --- | ---: | ---: | ---: | ---: |
| Isolated from training actives | 45 | 0.419 | 0.496 | **+0.077** |
| Close to a training active | 46 | 0.865 | 0.859 | −0.006 |

```
difference in shift          t = 1.71,   p = 0.091
spearman(similarity, shift)  ρ = −0.117, p = 0.269
```

Weighting *raised* isolated actives by roughly eight percentile points —
the opposite of the proposed mechanism — and left well-connected actives
unchanged. Neither comparison reaches significance, so the correct conclusion
is that **the proposed mechanism is not supported**. A replacement
explanation (that AUPRC is dominated by the top of the ranking, where the
reordering is harmful, while the gains occur in the middle) is consistent
with the EF @ 1% decline but is likewise untested.

---

## 9. Methodological incidents

Two defects were found and corrected during the work. Both are recorded
because each affected published numbers, and because they share a cause.

**Non-deterministic training.** Re-running the GNN with identical seeds
produced different results (best epochs 34/21/46 against 19/32/11; AUPRC
0.131 ± 0.042 against 0.167 ± 0.006). The GINE layer aggregates with
`index_add_`, documented as non-deterministic: when threads add into the same
row the summation order varies, and floating-point addition is not
associative. Two runs diverged in the last bits of the first epoch's loss
(0.225786 against 0.226585). Because early stopping selects from a noisy,
nearly flat validation curve, a difference far below any meaningful tolerance
flipped the selected epoch and moved the headline by 28%. Resolved with
`torch.use_deterministic_algorithms(True)`; consecutive runs are now
byte-identical. All GIN results were recomputed, which **reversed a
conclusion**: logistic regression's apparently significant advantage over the
GIN (AUPRC p = 0.034) became p = 0.330.

**Overwritten predictions.** Saved predictions were keyed on split and model
but not on the run that produced them, so the ablation silently overwrote the
unweighted predictions. One error analysis was run against the wrong model
before this was detected. Predictions are now keyed on the run.

Both defects share a shape: a result that was cheap to recompute and never
recomputed. Neither would have surfaced through test failures, since both
produced plausible numbers. The first was caught only because saving
per-molecule predictions forced a re-run.

---

## 10. Limitations

- **Scaffold splitting is a proxy for novelty, not a guarantee.** Two distinct
  Murcko scaffolds can be chemically similar — a benzene-to-pyridine swap
  yields a new key and a near-identical molecule — so some similarity crosses
  the boundary regardless. Clustering by fingerprint similarity is stricter;
  scaffold splitting was chosen for comparability with published work.
- **Three splits is few.** Non-significance here means *not demonstrated*,
  not *no difference*. Settling the forest-versus-GIN comparison would require
  roughly ten or more splits.
- **Tuning asymmetry.** The baselines received a hyperparameter search; the
  network's architecture was fixed a priori with only the stopping epoch
  selected. This favours the baselines, and resolving it would require an
  architecture search beyond the CPU budget.
- **Validation is not a reliable selection signal on the deterministic
  split.** It is filled before test, so it receives the larger leftover
  scaffold groups while test receives the most isolated chemistry (positive
  rates 2.85% and 2.21%). Across six runs the correlation between validation
  and test AUPRC was −0.19. This is a property of the standard protocol, and
  the split was left unmodified to preserve comparability.
- **Label noise is unquantified.** The labels derive from single-run cell
  assays with both false positives (cytotoxicity read as inhibition) and
  false negatives. This caps achievable performance and cannot be measured
  from the data available.
- **Fingerprint-identical molecules straddling splits.** 644 molecules share
  an identical fingerprint with at least one other. Of these, 40 molecules
  (0.10%) cross a boundary in the deterministic split. Negligible, and it does
  not affect the graph network.
- **One similarity metric in the error analysis.** Tanimoto over Morgan
  fingerprints defines "unfamiliar" in the baselines' own terms, which mildly
  favours them in the quartile analysis.
- **Quartile AUPRC rests on 19–30 actives per bucket.** The monotone trend
  across four buckets and three models is the finding; individual cells are
  noisy.

---

## 11. Reproduction

Total runtime is approximately 2.5 hours on CPU, dominated by the graph
network.

```bash
python -m venv .venv
.venv/Scripts/activate          # source .venv/bin/activate on Unix
pip install -r requirements.txt

python scripts/download_data.py        # ~2 MB from the public MoleculeNet mirror
python scripts/prepare_data.py         # cleaning, scaffolds, splits
pytest -q                              # 75 tests

python scripts/run_baseline.py                                    # ~10 min
python scripts/run_gnn.py --max-epochs 60 --patience 8 \
    --splits scaffold_deterministic --model-seeds 0 1 2 \
    --out-prefix gnn_det                                          # ~40 min
python scripts/run_gnn.py --max-epochs 60 --patience 8 \
    --splits scaffold_random_seed0 scaffold_random_seed1 scaffold_random_seed2 \
    --out-prefix gnn_rand                                         # ~40 min

python scripts/run_baseline.py --class-weight balanced --out-prefix baseline_weighted
python scripts/run_gnn.py --max-epochs 60 --patience 8 --pos-weight balanced \
    --splits scaffold_deterministic --model-seeds 0 1 2 --out-prefix gnnw_det

python scripts/error_analysis.py
python scripts/make_figures.py
```

All randomness is seeded and training is deterministic; reported numbers
reproduce exactly.

---

## 12. Repository layout

```
src/
  data.py        loading, canonicalisation, Murcko scaffolds, deduplication
  split.py       scaffold and random splits, with overlap assertions
  features.py    Morgan fingerprints with on-disk caching
  graph.py       molecular graphs, atom/bond features, batching
  gnn.py         GINE layer and the GIN model
  evaluate.py    AUROC, AUPRC, enrichment factor, bootstrap intervals
scripts/         download, prepare, train, analyse, plot
tests/           75 tests; the split guarantees and graph batching are the load-bearing ones
results/         metrics, per-molecule predictions, error analysis
docs/
  PROJECT_LOG.md decision record written as the work proceeded
  diagrams.md    method figures
  figures/       all figures, generated from results/
```

---

## 13. Conclusions

1. **A graph neural network does not outperform Morgan fingerprint
   baselines on this dataset.** Across three paired scaffold splits the GIN
   reaches AUPRC 0.348 ± 0.043 against 0.395 ± 0.021 for the random forest
   and 0.366 ± 0.024 for logistic regression, and no pairwise difference
   between any two models is statistically significant on any metric or
   protocol. A learned graph representation buys nothing measurable over a
   hashed fingerprint here, at roughly fifty times the compute. With ~1,200
   training actives and single-assay labels, the data — not the
   representation — is the binding constraint.

2. **The near-parity of logistic regression with both richer models
   localises the signal.** A linear function of fragment presence cannot
   represent interactions between fragments, yet performs comparably. Most of
   the usable signal is therefore *which* fragments a molecule contains
   rather than which co-occur, which is also why there is little headroom for
   a model that learns its own representation to exploit.

3. **Structural leakage inflates AUPRC by a factor of roughly three.** The
   split protocol moves the headline number further than the model choice
   does — a result that bears directly on how published benchmark figures
   should be read.

4. **Full class balancing lowers AUPRC for every model on both scaffold
   protocols**, by 0.026 on average.

5. **The benchmark figure is a weighted average over two regimes.** All three
   models perform at chance on the quarter of test molecules least similar to
   their training data and at ten to twelve times chance on the most similar
   quarter. This qualifies conclusion 1 rather than displacing it: the models
   are indistinguishable from one another, and they are indistinguishable
   largely because none of them extrapolates beyond familiar chemistry.

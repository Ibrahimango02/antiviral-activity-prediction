# Diagrams

Working source for the figures. All six now appear in the README; this file
keeps them together with the reasoning behind each, which the report states
more briefly.

**Two formats, chosen by what the figure is.**

- **Mermaid** for anything whose content is a sequence or a hierarchy — a
  pipeline, a comparison of two procedures, a forward pass. Boxes and arrows
  are the right shape for these, and keeping them as text means they stay
  editable and render natively on GitHub.
- **Standalone SVG** in `figures/` for anything that depends on *drawing the
  thing itself* — a molecule, a neighbourhood, a spatial relationship. A box
  labelled "atoms two bonds away" states the fact; a drawing shows it. These
  carry their colours inline so they render anywhere.

| # | Figure | Format |
| --- | --- | --- |
| 1 | Pipeline, end to end | Mermaid |
| 2 | Random vs scaffold split | Mermaid |
| 3 | Morgan fingerprint construction | SVG |
| 4 | Message passing, growing receptive field | SVG |
| 5 | GIN layer and forward pass | Mermaid |
| 6 | Scaffold vs fragment | Mermaid |

**Result figures** are generated from `results/` by
`scripts/make_figures.py` rather than drawn by hand, so they regenerate
without retraining and cannot drift from the numbers in the log.

| Figure | File | Status |
| --- | --- | --- |
| AUPRC by split protocol | `figures/auprc-by-split.svg` | done |
| Precision-recall, both scaffold protocols | `figures/precision-recall.svg` | done |

Both training scripts write per-molecule test scores to
`results/predictions/`, which the precision-recall figure needs: summary
metrics cannot reconstruct a curve. Saving them also makes every result
recomputable without retraining, which is how the reproducibility defect
recorded in the Stage 3 log came to light.

---

## 1. The pipeline, end to end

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
    K --> L["Graph neural network<br/>stage 3"]
    I --> M["AUROC, AUPRC, EF"]
    J --> M
    L --> M

    style G fill:#FAEEDA,stroke:#854F0B,color:#1F1F1F
    style M fill:#E1F5EE,stroke:#0F6E56,color:#1F1F1F
```

The validation set chooses hyperparameters. The test set is scored once per
configuration and never used to choose anything.

---

## 2. Why the scaffold split matters

The same four molecules, split two ways. Molecules 1 and 2 share a core
skeleton; 3 and 4 share a different one.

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

In the random split, every test molecule has a close relative sitting in
training, so the model can score well by recognising the family. In the
scaffold split, no skeleton appears on both sides, so the test measures
performance on genuinely unseen chemistry.

Measured on this dataset, that difference is worth roughly a factor of three in
AUPRC — see the results section of the project log.

---

## 3. How a Morgan fingerprint is built

![Morgan fingerprint construction: an atom in a ring is highlighted with two
dashed shells marking its radius 1 and radius 2 neighbourhood; that fragment
passes through a hash function which sets one slot in a row of 2048 mostly
empty bits.](figures/morgan-fingerprint.svg)

Every molecule becomes the same fixed shape, which is what a random forest or
logistic regression requires. Molecules sharing fragments end up with
overlapping bit patterns, and that overlap is what lets the model transfer what
it learns from one molecule to a structurally related one.

Two consequences worth stating:

- **Collisions.** Different fragments can hash to the same bit, so a set bit
  means "some fragment hashed here", not "this specific fragment is present".
- **Not invertible.** You cannot reconstruct a molecule from its fingerprint,
  and one bit is not one interpretable chemical feature — which is why
  feature-importance plots over raw bits have limited value.

---

## 4. Message passing: how an atom's view grows

Each message-passing layer lets an atom gather information from one bond
further away. Three layers reach three bonds out.

![Message passing: the same seven-atom molecule three times. At the start only
the central atom is highlighted; after one layer its four direct neighbours
are too; after two layers the atoms a further bond away are
included.](figures/message-passing.svg)

The layer count is therefore a decision about how far each atom can see. Three
layers is roughly comparable in reach to the fingerprint's radius 2, but the
features are learned rather than fixed.

---

## 5. One GIN layer, and the full forward pass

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

Inside one layer, for every atom *v*:

```
h_v  <-  MLP( (1 + eps) * h_v  +  SUM over neighbours u of  ReLU(h_u + e_uv) )
```

The bond embedding `e_uv` is added to the neighbour's representation before the
non-linearity. Without it the model would see only *that* two atoms are bonded,
never *how* — bond type, conjugation and ring membership would be invisible.

**Sum, not mean.** Mean aggregation cannot distinguish an atom with two
identical neighbours from one with a single neighbour; a sum can. Chemically
that is the difference between a carbon bearing one methyl group and one
bearing two. This is the Graph Isomorphism Network choice and is why the model
is provably as expressive as the Weisfeiler–Lehman isomorphism test.

---

## 6. Scaffold vs fragment — two different things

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

The scaffold is the coarse picture — the whole core skeleton, boiled down to a
single label, used only for splitting fairly. Fragments are the fine detail —
an atom plus its immediate surroundings — used as the model's input. Two
molecules can have different scaffolds and still share many fragments, which is
exactly why a scaffold split reduces similarity across the split boundary
without eliminating it.

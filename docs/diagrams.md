# Diagrams

Written as Mermaid so GitHub renders them inline and they stay editable as
text. These are the figures the README draws on.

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

    style G fill:#FAEEDA,stroke:#854F0B
    style M fill:#E1F5EE,stroke:#0F6E56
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

    style RE fill:#FCEBEB,stroke:#A32D2D
    style SE fill:#E1F5EE,stroke:#0F6E56
```

In the random split, every test molecule has a close relative sitting in
training, so the model can score well by recognising the family. In the
scaffold split, no skeleton appears on both sides, so the test measures
performance on genuinely unseen chemistry.

Measured on this dataset, that difference is worth roughly a factor of three in
AUPRC — see the results section of the project log.

---

## 3. How a Morgan fingerprint is built

```mermaid
flowchart LR
    A["Molecule<br/>SMILES string"] --> B["For each atom,<br/>take its neighbourhood<br/>out to 2 bonds"]
    B --> C["Hash each fragment<br/>to an integer"]
    C --> D["Integer mod 2048<br/>sets one bit"]
    D --> E["2048-bit vector<br/>~39 bits set on average"]

    style E fill:#EEEDFE,stroke:#534AB7
```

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

## 4. Scaffold vs fragment — two different things

```mermaid
flowchart TD
    M["Aspirin<br/>CC(=O)Oc1ccccc1C(=O)O"]
    M --> S["Scaffold<br/>c1ccccc1<br/>(one label per molecule)"]
    M --> F["Fragments<br/>dozens per molecule"]
    S --> SU["Used for: deciding<br/>which split a molecule goes to"]
    F --> FU["Used for: the model's<br/>input features"]

    style S fill:#FAECE7,stroke:#993C1D
    style F fill:#EEEDFE,stroke:#534AB7
```

The scaffold is the coarse picture — the whole core skeleton, boiled down to a
single label, used only for splitting fairly. Fragments are the fine detail —
an atom plus its immediate surroundings — used as the model's input. Two
molecules can have different scaffolds and still share many fragments, which is
exactly why a scaffold split reduces similarity across the split boundary
without eliminating it.

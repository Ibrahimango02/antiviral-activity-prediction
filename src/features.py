"""Morgan fingerprints: the baseline molecular representation.

A Morgan (ECFP-style) fingerprint describes a molecule by the substructures it
contains. For every atom, the algorithm looks at the atom itself (radius 0),
then the atom plus its immediate neighbours (radius 1), then two bonds out
(radius 2). Each of those local environments is hashed into an integer, and
the integer is reduced modulo the fingerprint length to set one bit. The
result is a fixed-length binary vector saying "this molecule does / does not
contain a fragment that hashes here".

Why this is a strong baseline and not a straw man: substructure presence is
genuinely informative about activity, the representation needs no training,
and on screening datasets like this one it has repeatedly matched or beaten
graph neural networks. Beating it is not a formality.

Two consequences of the hashing worth being able to explain:

  Bit collisions. Different fragments can hash to the same bit, so a set bit
  means "some fragment hashed here", not "this specific fragment is present".
  Longer fingerprints collide less; 2048 bits is the common compromise.

  No inverse. You cannot reconstruct a molecule from its fingerprint, and a
  single bit is not a single interpretable chemical feature, which is why
  feature-importance plots over raw bits are of limited use.
"""

from __future__ import annotations

import pathlib

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

RADIUS = 2
N_BITS = 2048


def make_generator(radius: int = RADIUS, n_bits: int = N_BITS):
    """Radius 2 / 2048 bits, the ECFP4 convention.

    'Radius 2' and 'ECFP4' describe the same thing: ECFP's number counts bond
    diameter, which is twice the radius. Radius 2 captures fragments roughly
    the size of a functional group plus its surroundings -- large enough to be
    chemically meaningful, small enough that fragments recur across different
    molecules, which is what lets the model generalise at all.
    """
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def featurise_smiles(
    smiles: list[str] | np.ndarray,
    radius: int = RADIUS,
    n_bits: int = N_BITS,
) -> np.ndarray:
    """Return an (n_molecules, n_bits) uint8 matrix of binary fingerprints.

    Binary rather than count-based on purpose: the brief specifies binary, and
    for substructure-presence tasks counts rarely help while doubling the
    chance of the model keying on molecule size instead of chemistry.
    """
    generator = make_generator(radius, n_bits)
    features = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for row, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            # Cleaning already removed these; reaching here means a bug upstream.
            raise ValueError(f"unparseable SMILES reached the featuriser: {smi!r}")
        features[row] = generator.GetFingerprintAsNumPy(mol)
    return features


def featurise_cached(
    smiles: list[str] | np.ndarray,
    cache_path: str | pathlib.Path,
    radius: int = RADIUS,
    n_bits: int = N_BITS,
    force: bool = False,
) -> np.ndarray:
    """Featurise once and reuse.

    Fingerprinting 41k molecules takes well under a minute, but caching keeps
    repeated experiment runs inside the project's CPU budget and guarantees
    every model sees bit-identical features.
    """
    cache_path = pathlib.Path(cache_path)
    if cache_path.exists() and not force:
        features = np.load(cache_path)
        if features.shape == (len(smiles), n_bits):
            return features
    features = featurise_smiles(smiles, radius=radius, n_bits=n_bits)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    return features


def fingerprint_stats(features: np.ndarray) -> dict[str, float]:
    """Sanity numbers: how sparse the representation is, and whether it is degenerate."""
    per_molecule = features.sum(axis=1)
    return {
        "n_molecules": int(features.shape[0]),
        "n_bits": int(features.shape[1]),
        "mean_bits_set": float(per_molecule.mean()),
        "min_bits_set": int(per_molecule.min()),
        "density": float(features.mean()),
        "n_always_zero_bits": int((features.sum(axis=0) == 0).sum()),
        "n_duplicate_rows": int(features.shape[0] - len(np.unique(features, axis=0))),
    }

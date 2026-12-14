"""
Reference test for the shingles and fingerprints of a few molecules.

The shingles are SMILES strings that RDKit writes for fragments of a molecule, so they can
change with the RDKit release while mapchiral itself stays the same. This test stores the
expected result for six molecules and fails when the installed RDKit gives another one.

Two sets of reference values are stored, because RDKit 2025.09.4 changed the atom order of
the fragments returned by PathToSubmol:

    before_2025_09_4: RDKit releases up to 2025.09.3
    from_2025_09_4:   RDKit releases from 2025.09.4

A passing test covers these six molecules only. Other molecules can differ between two
releases of the same set.

Four of the six molecules have the same values in both sets. Menadione and tranylcypromine
differ. Each entry holds the first 12 characters of two SHA-1 digests: one of the sorted
shingles, one of the fingerprint (2048 permutations, radius 2).

Checked with RDKit 2022.03.5, 2023.09.6, 2024.03.5, 2025.09.3, 2025.09.4, 2025.09.6,
2026.03.6, 2026.09.2 and 2026.09.3, and with NumPy 1.26.4 and 2.2.6.

If this test fails with a newer RDKit release, fingerprints computed with that release
should not be compared with fingerprints stored from an earlier one.

Run from the repository root with: python -m pytest tests
"""
import re
from hashlib import sha1

import numpy as np
import pytest
from rdkit import Chem, rdBase

from mapchiral import mapchiral

REFERENCE = {
    "thalidomide": {
        "smiles": "C1CC(=O)NC(=O)[C@@H]1N2C(=O)C3=CC=CC=C3C2=O",
        "before_2025_09_4": ("226fb43a2673", "e9c194d0977d"),
        "from_2025_09_4": ("226fb43a2673", "e9c194d0977d"),
    },
    "nicotine": {
        "smiles": "CN1CCC[C@H]1c1cccnc1",
        "before_2025_09_4": ("b0152200d33f", "dd55a2689feb"),
        "from_2025_09_4": ("b0152200d33f", "dd55a2689feb"),
    },
    "dexamphetamine": {
        "smiles": "C[C@H](N)Cc1ccccc1",
        "before_2025_09_4": ("7b5e6cdb9853", "57c7dee487e6"),
        "from_2025_09_4": ("7b5e6cdb9853", "57c7dee487e6"),
    },
    "tamoxifen": {
        "smiles": "CC/C(=C(\\c1ccccc1)/c1ccc(OCCN(C)C)cc1)/c1ccccc1",
        "before_2025_09_4": ("358546b3d9e8", "59c8bbd7507b"),
        "from_2025_09_4": ("358546b3d9e8", "59c8bbd7507b"),
    },
    "menadione": {
        "smiles": "CC1=CC(=O)c2ccccc2C1=O",
        "before_2025_09_4": ("c2cff80013cb", "eb6d05f8e613"),
        "from_2025_09_4": ("5116053ca628", "0d7f39f09543"),
    },
    "tranylcypromine": {
        "smiles": "NC1CC1c1ccccc1",
        "before_2025_09_4": ("ba1897b205ee", "6a6277d70044"),
        "from_2025_09_4": ("6626024c223b", "6d0ec85b9c5e"),
    },
}


def rdkit_release() -> tuple:
    """Returns the installed RDKit release as a tuple of integers, e.g. (2025, 9, 4)."""
    return tuple(int(number) for number in re.findall(r"\d+", rdBase.rdkitVersion)[:3])


def reference_set() -> str:
    """Returns the name of the reference set that applies to the installed RDKit release."""
    return "before_2025_09_4" if rdkit_release() < (2025, 9, 4) else "from_2025_09_4"


def shingle_digest(smiles: str) -> str:
    """Returns the first 12 characters of the SHA-1 digest of the sorted shingles."""
    shingles = sorted(mapchiral.get_shingles(Chem.MolFromSmiles(smiles), max_radius=2))
    return sha1(b"\n".join(shingles)).hexdigest()[:12]


def fingerprint_digest(smiles: str) -> str:
    """Returns the first 12 characters of the SHA-1 digest of the fingerprint."""
    fingerprint = mapchiral.encode(Chem.MolFromSmiles(smiles), max_radius=2, n_permutations=2048)
    return sha1(np.asarray(fingerprint, dtype=np.uint64).tobytes()).hexdigest()[:12]


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_shingles_match_reference(name):
    expected_shingles, _ = REFERENCE[name][reference_set()]
    assert shingle_digest(REFERENCE[name]["smiles"]) == expected_shingles, (
        f"Shingles of {name} differ from the reference under RDKit {rdBase.rdkitVersion}."
    )


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_fingerprint_matches_reference(name):
    _, expected_fingerprint = REFERENCE[name][reference_set()]
    assert fingerprint_digest(REFERENCE[name]["smiles"]) == expected_fingerprint, (
        f"Fingerprint of {name} differs from the reference under RDKit {rdBase.rdkitVersion}."
    )

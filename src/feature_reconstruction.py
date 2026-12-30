import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem import Crippen, rdMolDescriptors

RDLogger.DisableLog("rdApp.warning")

# Feature specifications adapted from Bai et al. (2026).
# Original repository:
# https://github.com/Rithikkaa-17/-BBB_binary_classification

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "bbbp-reference" / "data"
OUTPUT = ROOT / "data" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)


# 1. Load the published dataset partitions.
# We preserve their original order and composition
# to ensure a fair reproduction of the experiment.

train = pd.read_csv(
    REFERENCE / "BBBP_train_split.csv",
    keep_default_na=False
)

valid = pd.read_csv(
    REFERENCE / "BBBP_valid_split.csv",
    keep_default_na=False
)

test = pd.read_csv(
    REFERENCE / "BBBP_test_split.csv",
    keep_default_na=False
)

external = pd.read_csv(
    REFERENCE / "external_B3DB_filtered.csv",
    keep_default_na=False
)

print("Training molecules:", len(train))
print("Validation molecules:", len(valid))
print("Internal test molecules:", len(test))
print("External molecules:", len(external))

assert len(train) == 1632
assert len(valid) == 159
assert len(test) == 248
assert len(external) == 2201


# 2. Verify that no molecular scaffolds are shared
# between the original training, validation and test sets.

train_scaffolds = set(train["scaffold"])
valid_scaffolds = set(valid["scaffold"])
test_scaffolds = set(test["scaffold"])

assert not train_scaffolds.intersection(valid_scaffolds)
assert not train_scaffolds.intersection(test_scaffolds)
assert not valid_scaffolds.intersection(test_scaffolds)

dev_scaffolds = train_scaffolds | valid_scaffolds

external_overlap = external["scaffold"].isin(
    dev_scaffolds
).to_numpy()

assert external_overlap.sum() == 735

print("\nExternal molecules with familiar scaffolds:",
      external_overlap.sum())

print("External molecules with unseen scaffolds:",
      (~external_overlap).sum())


# 3. Extract molecular features using the same
# specifications as the original research.
# Each molecule is represented by 2048 fingerprint bits
# and 10 physicochemical descriptors.

def extract_features(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid molecule: {smiles}")

    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048
    )

    fingerprint_array = np.zeros(2048, dtype=np.uint8)

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        fingerprint_array
    )

    descriptors = [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
        mol.GetNumHeavyAtoms()
    ]

    return fingerprint_array, descriptors


# 4. Construct the feature matrices for each partition.
# Fingerprints and descriptors are stored separately
# because we will need the fingerprints for similarity
# analysis later in the project.

partitions = {
    "tr": (train, "smiles", "p_np"),
    "va": (valid, "smiles", "p_np"),
    "te": (test, "smiles", "p_np"),
    "ex": (external, "SMILES", "y")
}

arrays = {}

for key, (frame, smiles_col, label_col) in partitions.items():

    fingerprints = []
    descriptors = []

    for smiles in frame[smiles_col]:

        fp, desc = extract_features(smiles)

        fingerprints.append(fp)
        descriptors.append(desc)

    M = np.array(fingerprints, dtype=np.uint8)

    D = np.nan_to_num(
        np.array(descriptors, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    X = np.concatenate([M, D], axis=1)

    y = frame[label_col].to_numpy(dtype=int)

    # Verify the dimensions, numerical values and labels.

    assert X.shape == (len(frame), 2058)
    assert np.isfinite(X).all()
    assert set(np.unique(y)) == {0, 1}

    arrays[f"X{key}_m"] = M
    arrays[f"X{key}_d"] = D
    arrays[f"X{key}_c"] = X
    arrays[f"y{key}"] = y

    print(f"\n{key} fused matrix: {X.shape}")


# 5. Combine training and validation data to construct
# the development set used for final model training.

for suffix in ["m", "d", "c"]:

    arrays[f"Xdv_{suffix}"] = np.concatenate([
        arrays[f"Xtr_{suffix}"],
        arrays[f"Xva_{suffix}"]
    ], axis=0)

arrays["ydv"] = np.concatenate([
    arrays["ytr"],
    arrays["yva"]
])

arrays["ext_in_dev"] = external_overlap

print("\nDevelopment matrix:", arrays["Xdv_c"].shape)


# 6. Save the reconstructed features and labels as a
# compressed NumPy archive for subsequent experiments.

np.savez_compressed(
    OUTPUT / "reconstructed_features.npz",
    **arrays
)

print("\nFeature reconstruction completed successfully.")
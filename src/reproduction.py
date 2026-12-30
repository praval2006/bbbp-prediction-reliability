import json
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    matthews_corrcoef,
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)


# 1. Load the reconstructed molecular features.

data = np.load(
    ROOT / "data/processed/reconstructed_features.npz"
)

X_train, y_train = data["Xtr_c"], data["ytr"]
X_valid, y_valid = data["Xva_c"], data["yva"]
X_dev, y_dev = data["Xdv_c"], data["ydv"]
X_test, y_test = data["Xte_c"], data["yte"]
X_external, y_external = data["Xex_c"], data["yex"]

external_overlap = data["ext_in_dev"].astype(bool)

SEEDS = [7, 21, 42, 84, 123]


# 2. Reconstruct the Random Forest using the
# hyperparameters specified in the original study.

def create_model(seed):

    return RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )


# 3. Find the classification threshold that maximises
# MCC on the validation dataset.

def select_threshold(y_true, probabilities):

    thresholds = np.arange(0.05, 0.96, 0.01)

    mcc_scores = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        mcc = matthews_corrcoef(y_true, predictions)

        mcc_scores.append(mcc)

    best_index = np.argmax(mcc_scores)

    return float(thresholds[best_index])


# 4. Repeat the published training protocol across
# five random seeds to account for model randomness.

internal_probabilities = []
external_probabilities = []

internal_auc = []
external_auc = []

selected_thresholds = []

for seed in SEEDS:

    print(f"\nTraining with seed {seed}...", flush=True)

    # Initially train using only the training partition.
    initial_model = create_model(seed)
    initial_model.fit(X_train, y_train)

    validation_probs = initial_model.predict_proba(
        X_valid
    )[:, 1]

    threshold = select_threshold(
        y_valid,
        validation_probs
    )

    selected_thresholds.append(threshold)

    del initial_model

    # Retrain using the complete development dataset
    # after establishing the classification threshold.

    final_model = create_model(seed)
    final_model.fit(X_dev, y_dev)

    test_probs = final_model.predict_proba(
        X_test
    )[:, 1]

    external_probs = final_model.predict_proba(
        X_external
    )[:, 1]

    internal_probabilities.append(test_probs)
    external_probabilities.append(external_probs)

    test_auc = roc_auc_score(y_test, test_probs)

    ext_auc = roc_auc_score(y_external, external_probs)

    internal_auc.append(test_auc)
    external_auc.append(ext_auc)

    print(f"Threshold: {threshold:.2f}")
    print(f"Internal ROC-AUC: {test_auc:.4f}")
    print(f"External ROC-AUC: {ext_auc:.4f}")

    del final_model


# 5. Average predictions across all five models
# and use the median selected classification threshold.

internal_mean_probs = np.mean(
    internal_probabilities,
    axis=0
)

external_mean_probs = np.mean(
    external_probabilities,
    axis=0
)

final_threshold = float(np.median(selected_thresholds))


# 6. Evaluate the final combined predictor.

def evaluate(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "mcc": float(
            matthews_corrcoef(y_true, predictions)
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


internal_results = evaluate(
    y_test,
    internal_mean_probs,
    final_threshold
)

external_results = evaluate(
    y_external,
    external_mean_probs,
    final_threshold
)

familiar_auc = roc_auc_score(
    y_external[external_overlap],
    external_mean_probs[external_overlap]
)

unseen_auc = roc_auc_score(
    y_external[~external_overlap],
    external_mean_probs[~external_overlap]
)


# 7. Summarise and save the reproduced results.

results = {
    "seeds": SEEDS,
    "selected_thresholds": selected_thresholds,
    "final_threshold": final_threshold,
    "internal_auc_mean": float(np.mean(internal_auc)),
    "internal_auc_sd": float(np.std(internal_auc, ddof=1)),
    "external_auc_mean": float(np.mean(external_auc)),
    "external_auc_sd": float(np.std(external_auc, ddof=1)),
    "internal": internal_results,
    "external": external_results,
    "familiar_scaffold_auc": float(familiar_auc),
    "unseen_scaffold_auc": float(unseen_auc)
}

print("\nREPRODUCTION RESULTS")

print(f"Internal mean ROC-AUC: {np.mean(internal_auc):.4f}")
print(f"External mean ROC-AUC: {np.mean(external_auc):.4f}")
print(f"Final threshold: {final_threshold:.2f}")

print(f"Familiar scaffold ROC-AUC: {familiar_auc:.4f}")
print(f"Unseen scaffold ROC-AUC: {unseen_auc:.4f}")

with open(
    RESULTS / "reproduction_metrics.json",
    "w"
) as file:

    json.dump(results, file, indent=4)


# Save the probabilities for our subsequent reliability
# experiment so that we do not need to retrain the models.

np.savez_compressed(
    RESULTS / "reproduced_predictions.npz",
    internal_probabilities=internal_mean_probs,
    external_probabilities=external_mean_probs,
    internal_per_seed=np.array(internal_probabilities),
    external_per_seed=np.array(external_probabilities),
    y_internal=y_test,
    y_external=y_external,
    threshold=final_threshold,
    external_overlap=external_overlap
)

print("\nModel reproduction completed successfully.")
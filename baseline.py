import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)

from dataset import (
    read_records,
    masked_labels,
    VOCAB,
    IGNORE
)

RADIUS = 5
WIDTH = 2 * RADIUS + 1
V = len(VOCAB) + 1


def windows(sequence):
    tokens = np.array([
        VOCAB.get(aa, VOCAB["X"])
        for aa in sequence
    ])

    padded = np.pad(tokens, RADIUS)

    return np.lib.stride_tricks.sliding_window_view(
        padded, WIDTH
    )


def fit_baselines(records):
    counts = np.ones((WIDTH, 3, V))
    prior = np.ones(3)

    for row in records:
        y = np.array(masked_labels(row))
        mask = y != IGNORE

        features = windows(row["sequence"])[mask]
        labels = y[mask]

        prior += np.bincount(labels, minlength=3)

        for j in range(WIDTH):
            np.add.at(
                counts[j],
                (labels, features[:, j]),
                1
            )

    log_prior = np.log(prior / prior.sum())

    log_probs = np.log(
        counts / counts.sum(axis=2, keepdims=True)
    )

    return log_prior, log_probs


def predict(sequence, log_prior, log_probs, method):
    features = windows(sequence)

    scores = np.broadcast_to(
        log_prior, (len(sequence), 3)
    ).copy()

    if method == "propensity":
        scores += log_probs[
            RADIUS
        ][:, features[:, RADIUS]].T

    elif method == "local_context":
        for j in range(WIDTH):
            scores += log_probs[j][
                :, features[:, j]
            ].T

    return scores.argmax(axis=1)


def metrics(y, pred):
    return {
        "residues": len(y),
        "Q3_accuracy": float(
            accuracy_score(y, pred)
        ),
        "macro_F1": float(
            f1_score(
                y, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1, 2]
        ).tolist()
    }


def main():
    train = read_records("train")
    valid = read_records("valid")

    print("Fitting baselines...", flush=True)

    log_prior, log_probs = fit_baselines(train)

    results = {}

    for method in [
        "majority",
        "propensity",
        "local_context"
    ]:
        truth = []
        predictions = []

        for row in valid:
            y = np.array(masked_labels(row))
            mask = y != IGNORE

            pred = predict(
                row["sequence"],
                log_prior,
                log_probs,
                method
            )

            truth.extend(y[mask])
            predictions.extend(pred[mask])

        results[method] = metrics(truth, predictions)

    Path("results/baseline_validation.json").write_text(
        json.dumps(results, indent=2)
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

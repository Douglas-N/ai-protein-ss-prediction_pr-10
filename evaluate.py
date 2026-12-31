import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from dataset import (
    ProteinDataset,
    read_records,
    collate_batch,
    IGNORE
)

from baseline import (
    fit_baselines,
    predict,
    metrics
)

from model import ProteinSSModel


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        "models/best_q3.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    model = ProteinSSModel(
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.to(device)
    model.eval()

    log_prior, log_probs = fit_baselines(
        read_records("train")
    )

    methods = [
        "majority",
        "propensity",
        "local_context",
        "BiLSTM"
    ]

    results = {}
    table = []

    for split in ["cb513", "ts115", "casp12"]:

        print(f"\nEvaluating {split}...", flush=True)

        data = ProteinDataset(split)

        loader = DataLoader(
            data,
            batch_size=16,
            collate_fn=collate_batch,
            shuffle=False
        )

        truth = []
        predictions = {
            method: [] for method in methods
        }

        offset = 0

        with torch.no_grad():
            for x, y, lengths in loader:

                output = model(
                    x.to(device), lengths
                )

                pred = output.argmax(
                    dim=-1
                ).cpu().numpy()

                for j, length in enumerate(lengths):

                    n = int(length)
                    labels = y[j, :n].numpy()
                    mask = labels != IGNORE

                    truth.extend(labels[mask])

                    sequence = data.records[
                        offset + j
                    ]["sequence"]

                    predictions["BiLSTM"].extend(
                        pred[j, :n][mask]
                    )

                    for method in methods[:-1]:

                        baseline_pred = predict(
                            sequence,
                            log_prior,
                            log_probs,
                            method
                        )

                        predictions[method].extend(
                            baseline_pred[mask]
                        )

                offset += len(lengths)

        results[split] = {
            "evaluated_records": len(data),
            "models": {}
        }

        for method in methods:

            scores = metrics(
                truth, predictions[method]
            )

            results[split]["models"][method] = scores

            table.append({
                "dataset": split,
                "model": method,
                "residues": scores["residues"],
                "Q3_accuracy": scores["Q3_accuracy"],
                "macro_F1": scores["macro_F1"]
            })

    Path("results/benchmark_metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    summary = pd.DataFrame(table)

    summary.to_csv(
        "results/benchmark_summary.csv",
        index=False
    )

    print("\nBenchmark results:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

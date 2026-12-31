import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from dataset import ProteinDataset, collate_batch, IGNORE
from model import ProteinSSModel


def make_loader(dataset, batch_size, seed=None):
    indices = sorted(
        range(len(dataset)),
        key=lambda i: len(dataset.records[i]["sequence"])
    )

    batches = [
        indices[i:i + batch_size]
        for i in range(0, len(indices), batch_size)
    ]

    if seed is not None:
        random.Random(seed).shuffle(batches)

    return DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_batch,
        num_workers=0
    )


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=IGNORE
    )

    total_loss = 0.0
    total_correct = 0
    total_residues = 0

    truth = []
    predictions = []

    for i, (x, y, lengths) in enumerate(loader):

        mask_cpu = y != IGNORE
        n = int(mask_cpu.sum())

        if not n:
            continue

        x = x.to(device)
        labels = y.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(x, lengths)

            loss = criterion(
                output.reshape(-1, 3),
                labels.reshape(-1)
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        pred = output.detach().argmax(dim=-1).cpu()

        total_loss += loss.item() * n
        total_correct += int(
            (pred[mask_cpu] == y[mask_cpu]).sum()
        )
        total_residues += n

        if not training:
            truth.extend(y[mask_cpu].tolist())
            predictions.extend(pred[mask_cpu].tolist())

        if training and (i + 1) % 50 == 0:
            print(
                f"Batch {i + 1}/{len(loader)} "
                f"| Loss: {total_loss / total_residues:.4f}",
                flush=True
            )

    result = {
        "loss": total_loss / total_residues,
        "Q3_accuracy": total_correct / total_residues,
        "residues": total_residues
    }

    if not training:
        result["macro_F1"] = float(
            f1_score(
                truth,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        )

    return result


def main():
    config = yaml.safe_load(
        Path("config.yaml").read_text()
    )

    seed = config["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device, flush=True)

    train = ProteinDataset("train")
    valid = ProteinDataset("valid")

    model = ProteinSSModel(
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    valid_loader = make_loader(
        valid, config["batch_size"]
    )

    Path("models").mkdir(exist_ok=True)

    best_accuracy = -1.0
    history = []

    for epoch in range(config["epochs"]):
        start = time.time()

        print(
            f"\nEpoch {epoch + 1}/{config['epochs']}",
            flush=True
        )

        train_loader = make_loader(
            train,
            config["batch_size"],
            seed + epoch
        )

        training = run_epoch(
            model, train_loader, device, optimizer
        )

        validation = run_epoch(
            model, valid_loader, device
        )

        record = {
            "epoch": epoch + 1,
            "train": training,
            "validation": validation,
            "seconds": round(time.time() - start, 1)
        }

        history.append(record)

        print(json.dumps(record, indent=2), flush=True)

        if validation["Q3_accuracy"] > best_accuracy:
            best_accuracy = validation["Q3_accuracy"]

            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "epoch": epoch + 1
            }, "models/best_q3.pt")

            print("Best checkpoint saved.", flush=True)

        Path("results/training_history.json").write_text(
            json.dumps(history, indent=2)
        )

    print("Training completed.")


if __name__ == "__main__":
    main()

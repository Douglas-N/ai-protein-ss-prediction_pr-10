from pathlib import Path

import numpy as np
import pytest
import torch

from dataset import (
    masked_labels,
    collate_batch,
    read_records,
    VOCAB,
    PAD,
    IGNORE
)

from model import ProteinSSModel
from baseline import (
    windows,
    fit_baselines,
    predict,
    metrics
)


def test_residue_mask():
    row = {
        "ss3": [0, 1, 2],
        "disorder": [1, 0, 1],
        "valid_mask": [1, 1, 0]
    }

    assert masked_labels(row) == [0, IGNORE, IGNORE]


def test_optional_evaluation_mask():
    row = {
        "ss3": [0, 1, 2],
        "disorder": [1, 0, 1]
    }

    assert masked_labels(row) == [0, IGNORE, 2]


def test_padding():
    x, y, lengths = collate_batch([
        (torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2])),
        (torch.tensor([2]), torch.tensor([1]))
    ])

    assert x.shape == y.shape == (2, 3)
    assert x[1, 1].item() == PAD
    assert y[1, 1].item() == IGNORE
    assert lengths.tolist() == [3, 1]


def test_vocabulary():
    assert len(VOCAB) == 21
    assert len(set(VOCAB.values())) == 21
    assert PAD not in VOCAB.values()


def test_model_output_shape():
    model = ProteinSSModel()

    x = torch.tensor([[1, 2, 3, 4]])

    output = model(x, torch.tensor([4]))

    assert output.shape == (1, 4, 3)


def test_padding_invariance():
    model = ProteinSSModel()
    model.eval()

    with torch.no_grad():
        a = model(
            torch.tensor([[1, 2, 3]]),
            torch.tensor([3])
        )

        b = model(
            torch.tensor([[1, 2, 3, 0, 0]]),
            torch.tensor([3])
        )

    assert torch.allclose(
        a, b[:, :3],
        atol=1e-5,
        rtol=1e-5
    )


def test_backward_pass():
    model = ProteinSSModel()

    output = model(
        torch.tensor([[1, 2, 3]]),
        torch.tensor([3])
    )

    loss = torch.nn.CrossEntropyLoss()(
        output.reshape(-1, 3),
        torch.tensor([0, 1, 2])
    )

    loss.backward()

    assert torch.isfinite(loss)
    assert model.fc.weight.grad is not None


def test_context_windows():
    result = windows("ACDE")

    assert result.shape == (4, 11)


def test_baseline_prediction():
    records = [{
        "sequence": "ACDEFG",
        "ss3": [0, 1, 2, 0, 1, 2],
        "disorder": [1] * 6
    }]

    prior, probabilities = fit_baselines(records)

    result = predict(
        "ACDEFG",
        prior,
        probabilities,
        "local_context"
    )

    assert len(result) == 6
    assert set(result).issubset({0, 1, 2})


def test_perfect_prediction():
    result = metrics(
        [0, 1, 2],
        [0, 1, 2]
    )

    assert result["Q3_accuracy"] == 1.0
    assert result["macro_F1"] == 1.0


@pytest.mark.skipif(
    not Path("data/processed/train_final.jsonl").exists(),
    reason="Processed dataset not available"
)
def test_no_exact_sequence_leakage():
    train = {
        r["sequence"] for r in read_records("train")
    }

    valid = {
        r["sequence"] for r in read_records("valid")
    }

    assert train.isdisjoint(valid)

    for split in ["cb513", "ts115", "casp12"]:

        test = {
            r["sequence"] for r in read_records(split)
        }

        assert train.isdisjoint(test)
        assert valid.isdisjoint(test)

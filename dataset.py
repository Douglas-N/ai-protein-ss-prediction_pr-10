import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"
VOCAB = {
    aa: i + 1
    for i, aa in enumerate(AMINO_ACIDS)
}

PAD = 0
IGNORE = -100


def read_records(split):
    filename = (
        f"{split}_final.jsonl"
        if split in ("train", "valid")
        else f"{split}.jsonl"
    )

    path = Path("data/processed") / filename

    with path.open() as source:
        return [json.loads(line) for line in source]


def masked_labels(record, task="ss3"):
    labels = record[task]
    resolved = record["disorder"]
    valid = record.get(
        "valid_mask", [1] * len(labels)
    )

    return [
        int(label) if r and v else IGNORE
        for label, r, v in zip(labels, resolved, valid)
    ]


class ProteinDataset(Dataset):

    def __init__(self, split="train", task="ss3"):
        self.task = task

        self.records = [
            row for row in read_records(split)
            if any(
                y != IGNORE
                for y in masked_labels(row, task)
            )
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records[idx]

        tokens = [
            VOCAB.get(aa, VOCAB["X"])
            for aa in row["sequence"]
        ]

        labels = masked_labels(row, self.task)

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long)
        )


def collate_batch(batch):
    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(seq) for seq in sequences]
    )

    x = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=PAD
    )

    y = pad_sequence(
        labels,
        batch_first=True,
        padding_value=IGNORE
    )

    return x, y, lengths

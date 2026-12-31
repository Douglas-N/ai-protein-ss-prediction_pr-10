import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Bio import SeqIO
from dataset import VOCAB
from model import ProteinSSModel

START = 94
END = 312
CLASSES = "HEC"

VARIANTS = {
    "Y220C": ("Y", 220, "C"),
    "R175H": ("R", 175, "H"),
    "R273H": ("R", 273, "H")
}


def predict_structure(model, sequence, device):
    tokens = torch.tensor([[
        VOCAB.get(aa, VOCAB["X"])
        for aa in sequence
    ]]).to(device)

    lengths = torch.tensor([len(sequence)])

    with torch.no_grad():
        output = model(tokens, lengths)

        return output.softmax(
            dim=-1
        )[0].cpu().numpy()


def main():
    record = SeqIO.read(
        "data/raw/P04637.fasta", "fasta"
    )

    full_sequence = str(record.seq)

    assert "P04637" in record.id
    assert len(full_sequence) == 393

    wild_type = full_sequence[START - 1:END]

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

    wt = predict_structure(
        model, wild_type, device
    )

    positions = np.arange(START, END + 1)

    summary = []
    details = []

    for name, (original, position, replacement) in VARIANTS.items():

        index = position - START

        assert wild_type[index] == original

        mutant = (
            wild_type[:index]
            + replacement
            + wild_type[index + 1:]
        )

        prediction = predict_structure(
            model, mutant, device
        )

        wt_class = wt.argmax(axis=1)
        mt_class = prediction.argmax(axis=1)

        changes = wt_class != mt_class

        distance = 0.5 * np.abs(
            prediction - wt
        ).sum(axis=1)

        local = np.abs(
            positions - position
        ) <= 10

        summary.append({
            "variant": name,
            "construct": f"{START}-{END}",
            "residues": len(wild_type),
            "Q3_class_changes": int(changes.sum()),
            "local_Q3_changes": int(
                changes[local].sum()
            ),
            "local_mean_probability_shift": float(
                distance[local].mean()
            ),
            "max_probability_shift": float(
                distance.max()
            ),
            "max_shift_position": int(
                positions[distance.argmax()]
            )
        })

        for i, pos in enumerate(positions):
            details.append({
                "variant": name,
                "position": int(pos),
                "wt_residue": wild_type[i],
                "mutant_residue": mutant[i],
                "wt_Q3": CLASSES[wt_class[i]],
                "mutant_Q3": CLASSES[mt_class[i]],
                "probability_shift": float(distance[i]),
                "wt_H": float(wt[i, 0]),
                "wt_E": float(wt[i, 1]),
                "wt_C": float(wt[i, 2]),
                "mutant_H": float(prediction[i, 0]),
                "mutant_E": float(prediction[i, 1]),
                "mutant_C": float(prediction[i, 2])
            })

    Path("results/p53_case_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    pd.DataFrame(details).to_csv(
        "results/p53_residue_predictions.csv",
        index=False
    )

    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

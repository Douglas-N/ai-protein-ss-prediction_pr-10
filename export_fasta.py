import json
from pathlib import Path

root = Path("data/processed")

groups = {
    "train": ["train_clean"],
    "valid": ["valid_clean"],
    "test": ["cb513", "ts115", "casp12"],
    "heldout": ["valid_clean", "cb513", "ts115", "casp12"]
}

for name, splits in groups.items():
    count = 0

    with (root / f"{name}.fasta").open("w") as out:
        for split in splits:
            with (root / f"{split}.jsonl").open() as source:
                for i, line in enumerate(source):
                    row = json.loads(line)

                    out.write(
                        f">{split}_{i}\n"
                        f"{row['sequence']}\n"
                    )

                    count += 1

    print(f"{name}: {count} sequences")

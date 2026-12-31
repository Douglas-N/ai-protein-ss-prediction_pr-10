import json
import tarfile
from pathlib import Path
from collections import Counter

import ijson

archive = Path("data/raw/secondary_structure.tar.gz")
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

splits = ["train", "valid", "cb513", "ts115", "casp12"]
summary = {}
sequences = {}

with tarfile.open(archive, "r|gz") as tar:
    for member in tar:
        filename = Path(member.name).name

        split = next(
            (
                s for s in splits
                if filename == f"secondary_structure_{s}.json"
            ),
            None
        )

        if split is None:
            continue

        print(f"\nProcessing {split}...", flush=True)

        count = 0
        residues = 0
        classes = Counter()
        lengths = []
        sequences[split] = set()

        stream = tar.extractfile(member)

        with (output / f"{split}.jsonl").open("w") as out:
            for item in ijson.items(stream, "item", use_float=True):

                seq = item["primary"]
                ss3 = list(item["ss3"])
                ss8 = list(item["ss8"])

                if not (len(seq) == len(ss3) == len(ss8)):
                    raise ValueError(
                        f"Annotation length mismatch: {item['id']}"
                    )

                if not set(ss3).issubset(range(3)):
                    raise ValueError("Invalid Q3 labels")

                if not set(ss8).issubset(range(8)):
                    raise ValueError("Invalid Q8 labels")

                record = {
                    "id": item["id"],
                    "sequence": seq,
                    "ss3": ss3,
                    "ss8": ss8
                }

                for key in ["disorder", "valid_mask"]:
                    if key in item:
                        mask = list(item[key])

                        if len(mask) != len(seq):
                            raise ValueError(f"Invalid mask: {key}")

                        if not set(mask).issubset({0, 1}):
                            raise ValueError(f"Non-binary mask: {key}")

                        record[key] = [int(x) for x in mask]

                out.write(json.dumps(record) + "\n")

                count += 1
                residues += len(seq)
                lengths.append(len(seq))
                classes.update(ss3)
                sequences[split].add(seq)

        if not count:
            raise ValueError(f"Empty split: {split}")

        summary[split] = {
            "records": count,
            "unique_sequences": len(sequences[split]),
            "residues": residues,
            "min_length": min(lengths),
            "max_length": max(lengths),
            "mean_length": round(residues / count, 2),
            "q3_distribution": dict(classes)
        }

        print(json.dumps(summary[split], indent=2))

if set(summary) != set(splits):
    raise ValueError("One or more expected splits are missing")

overlap = {
    split: len(sequences["train"] & sequences[split])
    for split in splits
    if split != "train"
}

report = {
    "dataset": "TAPE Secondary Structure",
    "splits": summary,
    "exact_sequence_overlap_with_train": overlap
}

Path("results/dataset_summary.json").write_text(
    json.dumps(report, indent=2)
)

print("\nExact sequence overlap with training set:")
print(json.dumps(overlap, indent=2))
print("\nData preparation completed.")

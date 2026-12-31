import json
from pathlib import Path
from itertools import combinations

root = Path("data/processed")
splits = ["train", "valid", "cb513", "ts115", "casp12"]

data = {
    s: [
        json.loads(line)
        for line in (root / f"{s}.jsonl").open()
    ]
    for s in splits
}

seqs = {
    s: {row["sequence"] for row in rows}
    for s, rows in data.items()
}

report = {
    "exact_overlaps": {},
    "residue_coverage": {},
    "filtering": {}
}

for a, b in combinations(splits, 2):
    report["exact_overlaps"][f"{a}_vs_{b}"] = len(
        seqs[a] & seqs[b]
    )

for split, rows in data.items():
    total = 0
    resolved = 0
    eligible = 0
    empty = 0

    for row in rows:
        n = len(row["sequence"])
        mask = row["disorder"]
        valid = row.get("valid_mask", [1] * n)

        score = [
            int(a == 1 and b == 1)
            for a, b in zip(mask, valid)
        ]

        total += n
        resolved += sum(mask)
        eligible += sum(score)
        empty += int(sum(score) == 0)

    report["residue_coverage"][split] = {
        "total_residues": total,
        "resolved_residues": resolved,
        "eligible_residues": eligible,
        "records_without_eligible_residues": empty
    }

test_sequences = set().union(
    seqs["cb513"], seqs["ts115"], seqs["casp12"]
)

for split in ["train", "valid"]:
    excluded = test_sequences.copy()

    if split == "train":
        excluded |= seqs["valid"]

    kept = [
        row for row in data[split]
        if row["sequence"] not in excluded
    ]

    with (root / f"{split}_clean.jsonl").open("w") as out:
        for row in kept:
            out.write(json.dumps(row) + "\n")

    report["filtering"][split] = {
        "original": len(data[split]),
        "retained": len(kept),
        "removed": len(data[split]) - len(kept)
    }

Path("results/split_audit.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

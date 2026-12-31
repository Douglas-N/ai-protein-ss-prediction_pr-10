import json
import subprocess
from pathlib import Path

root = Path("data/processed")

report = {
    "mmseqs_version": subprocess.check_output(
        ["mmseqs", "version"], text=True
    ).strip(),
    "min_sequence_identity": 0.25,
    "min_coverage": 0.8,
    "evalue": 0.001,
    "splits": {}
}

for split in ["train", "valid"]:

    hits = Path(
        f"results/{split}_similarity.tsv"
    ).read_text().splitlines()

    excluded = {
        line.split("\t")[0]
        for line in hits
        if line.strip()
    }

    rows = [
        json.loads(line)
        for line in (root / f"{split}_clean.jsonl").open()
    ]

    kept = [
        row for i, row in enumerate(rows)
        if f"{split}_clean_{i}" not in excluded
    ]

    removed = len(rows) - len(kept)

    if removed != len(excluded):
        raise ValueError("Sequence ID mismatch")

    with (root / f"{split}_final.jsonl").open("w") as out:
        for row in kept:
            out.write(json.dumps(row) + "\n")

    report["splits"][split] = {
        "alignment_hits": len(hits),
        "records_before": len(rows),
        "records_removed": removed,
        "records_retained": len(kept),
        "residues_retained": sum(
            len(row["sequence"]) for row in kept
        )
    }

Path("results/similarity_audit.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

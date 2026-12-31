import json
from pathlib import Path
import pandas as pd
from hypothesis_v2 import FIELDS

notes = {
    ("H01", "direct"):
        "Incorrect enzymatic activity endpoint for p53.",

    ("H01", "rag"):
        "Plausible cavity stabilization hypothesis, but proposed "
        "DNA-contact mechanism requires structural validation.",

    ("H02", "direct"):
        "Unsupported compensatory zinc mechanism involving Y220C.",

    ("H02", "rag"):
        "Confuses zinc affinity and folding stability; "
        "misclassifies Y220C.",

    ("H03", "direct"):
        "Plausible DNA-contact mechanism; cited reference requires "
        "verification and assay does not discriminate mechanisms.",

    ("H03", "rag"):
        "Binding experiment is relevant, but proposed structural "
        "distortion is not independently established.",

    ("H01", "direct_af"):
        "Unsupported helix stabilization mechanism and "
        "inappropriate ligand selection.",

    ("H01", "rag_af"):
        "Literature-grounded cavity hypothesis, but zinc-mediated "
        "R273H rescue is an unsupported positive control.",

    ("H02", "direct_af"):
        "Wild-type structural confidence does not establish "
        "compensatory zinc coordination in a double mutant.",

    ("H02", "rag_af"):
        "Incorrect inference about zinc affinity from wild-type "
        "accessibility and structural confidence.",

    ("H03", "direct_af"):
        "Absolute solvent accessibility does not establish "
        "that a residue is buried.",

    ("H03", "rag_af"):
        "Plausible direct-contact hypothesis and relevant SPR assay; "
        "requires orthogonal folding assessment and kinetic analysis."
}

rows = []

for file in [
    "results/hypothesis_v2_runs.jsonl",
    "results/hypothesis_alphafold_runs.jsonl"
]:

    for line in Path(file).read_text().splitlines():

        row = json.loads(line)
        response = row.get("response") or {}
        key = (row["case_id"], row["method"])

        complete = all(
            isinstance(response.get(field), str)
            and response[field].strip()
            for field in FIELDS
        )

        rows.append({
            "case_id": key[0],
            "method": key[1],
            "fields_complete": complete,
            "seconds": row["seconds"],
            "scientific_review_note": notes[key],
            "review_status":
                "AI-assisted preliminary review; human review pending"
        })

df = pd.DataFrame(rows)

assert len(df) == 12
assert not df.duplicated(
    ["case_id", "method"]
).any()

df.to_csv(
    "results/hypothesis_review_draft.csv",
    index=False
)

print(df[[
    "case_id", "method",
    "fields_complete", "scientific_review_note"
]].to_string(index=False))

print("\nCompleteness by method:")

print(df.groupby("method")[
    "fields_complete"
].agg(["sum", "count"]))

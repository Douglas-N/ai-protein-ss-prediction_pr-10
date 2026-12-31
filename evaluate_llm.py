import json
import re
from pathlib import Path

import pandas as pd

cases = {
    c["id"]: c
    for c in json.loads(
        Path("benchmarks/literature_cases.json").read_text()
    )
}

runs = [
    json.loads(line)
    for line in Path("results/llm_runs.jsonl").read_text().splitlines()
]

required = {
    "status", "answer", "citations", "hypothesis",
    "experiment", "controls", "expected_result",
    "falsification", "limitations"
}

keys = [
    (r["case_id"], r["method"])
    for r in runs
]

assert len(keys) == len(set(keys)) == 24

rows = []

for run in runs:

    case = cases[run["case_id"]]

    response = run.get("response") or {}

    valid = (
        required.issubset(response)
        and response.get("status") in [
            "answered", "insufficient_evidence"
        ]
    )

    citations = response.get("citations", [])

    ids = set()

    for citation in citations:

        matches = re.findall(
            r"\bPMID\s*[:#]?\s*(\d{6,9})\b",
            citation,
            re.IGNORECASE
        )

        ids.update(matches)

        if re.fullmatch(r"\d{6,9}", citation.strip()):
            ids.add(citation.strip())

    expected = set(case["expected_sources"])

    retrieved = {
        x.split(":")[-1]
        for x in run["retrieved_sources"]
    }

    reference_hit = (
        bool(ids & expected)
        if expected else None
    )

    retrieved_citation_check = (
        bool(ids) and ids.issubset(retrieved)
        if run["method"] == "rag" and ids
        else None
    )

    design_complete = None

    if case["type"] == "hypothesis":

        fields = [
            "hypothesis",
            "experiment",
            "expected_result",
            "falsification"
        ]

        design_complete = (
            all(
                str(response.get(f, "")).strip()
                and not str(response.get(f, "")).rstrip().endswith(":")
                for f in fields
            )
            and bool(response.get("controls"))
        )

    rows.append({
        "case_id": run["case_id"],
        "method": run["method"],
        "type": case["type"],
        "structured_output_valid": valid,
        "status": response.get("status"),
        "expected_reference_hit": reference_hit,
        "citations_in_retrieved_docs": retrieved_citation_check,
        "design_fields_complete": design_complete,
        "abstention_status": (
            response.get("status") == "insufficient_evidence"
            if case["type"] == "abstain" else None
        ),
        "cited_pmids": ";".join(sorted(ids)),
        "reference_answer": case["reference"],
        "llm_answer": response.get("answer", ""),
        "hypothesis": response.get("hypothesis", ""),
        "experiment": response.get("experiment", ""),
        "controls": json.dumps(response.get("controls", [])),
        "expected_result": response.get("expected_result", ""),
        "falsification": response.get("falsification", ""),
        "limitations": response.get("limitations", ""),
        "seconds": run["seconds"]
    })

df = pd.DataFrame(rows)

df.to_csv(
    "results/llm_review.csv",
    index=False
)

columns = [
    "case_id",
    "method",
    "structured_output_valid",
    "expected_reference_hit",
    "design_fields_complete",
    "abstention_status"
]

print(df[columns].to_string(index=False))

summary = {}

for method, group in df.groupby("method"):

    summary[method] = {}

    for column in [
        "structured_output_valid",
        "expected_reference_hit",
        "citations_in_retrieved_docs",
        "design_fields_complete",
        "abstention_status"
    ]:

        scores = group[column].dropna()

        if len(scores):
            summary[method][column] = {
                "passed": int(scores.sum()),
                "total": len(scores),
                "rate": float(scores.mean())
            }

    summary[method]["mean_seconds"] = float(
        group["seconds"].mean()
    )

Path("results/llm_automatic_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nAutomatic assessment:")
print(json.dumps(summary, indent=2))

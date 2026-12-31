import json
import time

from pathlib import Path
from urllib.request import Request, urlopen

from retrieval import LiteratureRetriever

MODEL = "ministral-3:8b"
API = "http://localhost:11434/api/generate"

FIELDS = [
    "hypothesis",
    "evidence_basis",
    "experiment",
    "controls",
    "expected_observation",
    "falsification",
    "alternative_explanation",
    "limitations"
]

SCHEMA = {
    "type": "object",
    "properties": {
        field: {"type": "string"}
        for field in FIELDS
    },
    "required": FIELDS,
    "additionalProperties": False
}

SYSTEM = """
You are a molecular biophysics researcher designing
a prospective experiment.

A hypothesis does NOT require prior experimental proof.
It must be biologically plausible and falsifiable.

Propose one specific hypothesis, rather than describing
a generic experimental framework.

Distinguish observed experimental findings, computational
predictions, and the proposed untested hypothesis.

Identify a measurable experimental endpoint, appropriate
controls, expected observations and a clear result that
would refute the hypothesis.

Separate protein folding or stability from DNA binding
and functional rescue.

Do not infer binding affinity, thermodynamic stability,
drug efficacy or causal mechanisms directly from Q3.

Use only supported publication identifiers. If evidence
is unavailable, state that limitation without inventing
references.

Each field should contain one or two concise, complete
sentences. No introductory phrases, unfinished lists,
placeholders or markdown.

Return one JSON object only.
"""


def generate(prompt):
    body = {
        "model": MODEL,
        "system": SYSTEM,
        "prompt": prompt,
        "format": SCHEMA,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": 8192,
            "num_predict": 1600
        }
    }

    request = Request(
        API,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}
    )

    with urlopen(request, timeout=300) as response:
        return json.load(response)


def main():
    cases = json.loads(
        Path("benchmarks/literature_cases.json").read_text()
    )

    cases = [
        c for c in cases
        if c["type"] == "hypothesis"
    ]

    predictions = Path(
        "results/p53_case_summary.json"
    ).read_text()

    retriever = LiteratureRetriever()

    output = Path("results/hypothesis_v2_runs.jsonl")

    completed = set()

    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)

            completed.add(
                (row["case_id"], row["method"])
            )

    for case in cases:
        for method in ["direct", "rag"]:

            key = (case["id"], method)

            if key in completed:
                continue

            documents = (
                retriever.search(case["question"])
                if method == "rag" else []
            )

            context = "\n\n".join(
                f"{d['source_id']}\n"
                f"{d['title']}\n"
                f"{d['abstract']}"
                for d in documents
            ) or "No retrieved literature."

            prompt = (
                f"Research question:\n{case['question']}\n\n"
                f"Computational predictions:\n{predictions}\n\n"
                f"Retrieved evidence:\n{context}\n\n"
                "Propose a concise experimental hypothesis "
                "and complete every required field."
            )

            print(
                f"Running {case['id']} | {method}...",
                flush=True
            )

            start = time.time()

            result = generate(prompt)

            raw = result["response"]

            try:
                response = json.loads(raw)
                error = None
            except json.JSONDecodeError:
                response = None
                error = "Invalid JSON response"

            row = {
                "case_id": case["id"],
                "method": method,
                "model": MODEL,
                "retrieved_sources": [
                    d["source_id"] for d in documents
                ],
                "seconds": round(time.time() - start, 2),
                "response": response,
                "error": error,
                "raw_response": raw if error else None
            }

            with output.open("a") as out:
                out.write(json.dumps(row) + "\n")

            print("Completed:", row["seconds"], "seconds")

    print("Hypothesis v2 benchmark completed.")


if __name__ == "__main__":
    main()

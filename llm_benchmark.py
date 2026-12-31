import argparse
import json
import time

from pathlib import Path
from urllib.request import Request, urlopen

from retrieval import LiteratureRetriever

MODEL = "ministral-3:8b"
API = "http://localhost:11434/api/generate"

SCHEMA = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": [
                "answered",
                "insufficient_evidence"
            ]
        },
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {"type": "string"}
        },
        "hypothesis": {"type": "string"},
        "experiment": {"type": "string"},
        "controls": {
            "type": "array",
            "items": {"type": "string"}
        },
        "expected_result": {"type": "string"},
        "falsification": {"type": "string"},
        "limitations": {"type": "string"}
    },
    "required": [
        "status",
        "answer",
        "citations",
        "hypothesis",
        "experiment",
        "controls",
        "expected_result",
        "falsification",
        "limitations"
    ]
}

SYSTEM = """
You are a critical molecular research scientist.

Distinguish experimental evidence, computational predictions
and untested hypotheses.

Never invent numerical results or publication identifiers.
Cite PMID identifiers for sourced factual claims.
Paraphrase the evidence in your own words.

For hypothesis-generation questions, propose a falsifiable
biological hypothesis, an experiment, controls, expected
observations and a criterion that would refute the hypothesis.

For factual questions, leave the experimental design fields
empty if they are not applicable.

If the requested evidence is insufficient, explicitly abstain.
Never infer thermodynamic stability, drug efficacy or binding
affinity directly from secondary structure probabilities.

Return concise structured JSON.
"""


def call_model(prompt):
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
            "num_predict": 900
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    cases = json.loads(
        Path("benchmarks/literature_cases.json").read_text()
    )

    if args.limit:
        cases = cases[:args.limit]

    predictions = Path(
        "results/p53_case_summary.json"
    ).read_text()

    retriever = LiteratureRetriever()

    output = Path("results/llm_runs.jsonl")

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
                print(f"Skipping completed run: {key}")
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
            )

            if not context:
                context = "No retrieved documents."

            prompt = (
                f"Question:\n{case['question']}\n\n"
                f"Exploratory computational observations:\n"
                f"{predictions}\n\n"
                f"Retrieved evidence:\n{context}\n\n"
                "When retrieved evidence is provided, "
                "base factual literature claims on that evidence. "
                "If evidence is insufficient, state it clearly."
            )

            print(
                f"Running {case['id']} | {method}...",
                flush=True
            )

            start = time.time()

            response = call_model(prompt)

            raw = response["response"]

            try:
                parsed = json.loads(raw)
                error = None
            except json.JSONDecodeError:
                parsed = None
                error = "Invalid JSON response"

            row = {
                "case_id": case["id"],
                "type": case["type"],
                "method": method,
                "model": MODEL,
                "retrieved_sources": [
                    d["source_id"] for d in documents
                ],
                "seconds": round(time.time() - start, 2),
                "response": parsed,
                "raw_response": raw if error else None,
                "error": error
            }

            with output.open("a") as out:
                out.write(json.dumps(row) + "\n")

            print(
                f"Completed in {row['seconds']} seconds.",
                flush=True
            )

    print("Benchmark execution completed.")


if __name__ == "__main__":
    main()

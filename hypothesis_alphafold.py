import json
import time
from pathlib import Path
from hypothesis_v2 import generate, MODEL
from retrieval import LiteratureRetriever

cases = [
    c for c in json.loads(
        Path("benchmarks/literature_cases.json").read_text()
    )
    if c["type"] == "hypothesis"
]

predictions = Path(
    "results/p53_case_summary.json"
).read_text()

structural_context = Path(
    "results/alphafold_comparison.json"
).read_text()

retriever = LiteratureRetriever()

output = Path("results/hypothesis_alphafold_runs.jsonl")

completed = set()

if output.exists():
    for line in output.read_text().splitlines():
        row = json.loads(line)
        completed.add((row["case_id"], row["method"]))

for case in cases:

    for method in ["direct_af", "rag_af"]:

        key = (case["id"], method)

        if key in completed:
            continue

        documents = (
            retriever.search(case["question"])
            if method == "rag_af" else []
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
            f"Additional structural context:\n"
            f"{structural_context}\n\n"
            "This context comes from the predicted wild-type "
            "p53 monomer, AlphaFold AF_AFP04637F1, with "
            "secondary structure assigned by DSSP. "
            "pLDDT measures structural prediction confidence, "
            "not thermodynamic stability. "
            "Accessible surface area refers to the predicted "
            "wild-type monomer, not a mutant or DNA complex. "
            "Structural agreement is not experimental accuracy. "
            "These data do not establish mutation-induced "
            "structural changes or causal mechanisms.\n\n"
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
            "structural_source": "AF_AFP04637F1",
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

print("AlphaFold hypothesis benchmark completed.")

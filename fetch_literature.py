import json
import re
import html
import time

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request

SOURCES = {
    "16754663": "Full-length p53 stability and DNA binding",
    "23863845": "Structural basis of R273 contact mutations",
    "18650397": "Y220C cavity and ligand-mediated stabilization",
    "9405613": "Thermodynamic stability of p53 mutants",
    "17015838": "Structural mechanisms of oncogenic p53 mutations",
    "28320780": "Zinc metallochaperones and R175H reactivation",
    "33263541": "Zinc affinity, protein folding and mutant rescue",
    "36675980": "Thermal stability measured by fluorimetry",
    "36731759": "Computational modeling of R175H ligand interactions",
    "33538587": "Biophysical and cellular assays of zinc metallochaperones"
}

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def clean(text):
    return " ".join(
        html.unescape(
            re.sub(r"<[^>]+>", " ", text)
        ).split()
    )


def main():
    corpus = []

    for pmid, topic in SOURCES.items():

        params = urlencode({
            "query": f"EXT_ID:{pmid} AND SRC:MED",
            "resultType": "core",
            "format": "json"
        })

        request = Request(
            API + "?" + params,
            headers={
                "User-Agent": "ProteinSSResearchPrototype/0.1"
            }
        )

        with urlopen(request, timeout=45) as response:
            payload = json.load(response)

        matches = payload["resultList"]["result"]

        match = next(
            (
                r for r in matches
                if str(r.get("pmid")) == pmid
            ),
            None
        )

        if match is None or not match.get("abstractText"):
            raise ValueError(f"Missing evidence: PMID {pmid}")

        corpus.append({
            "source_id": f"PMID:{pmid}",
            "topic": topic,
            "title": clean(match["title"]),
            "abstract": clean(match["abstractText"]),
            "year": match.get("pubYear"),
            "doi": match.get("doi"),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        })

        print(
            f"Retrieved PMID {pmid}: {match['title']}",
            flush=True
        )

        time.sleep(0.3)

    output = Path("data/raw/p53_literature.jsonl")

    with output.open("w") as out:
        for row in corpus:
            out.write(json.dumps(row) + "\n")

    print(f"\nRetrieved {len(corpus)} publications.")


if __name__ == "__main__":
    main()

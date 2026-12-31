import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


class LiteratureRetriever:

    def __init__(self):
        with Path("data/raw/p53_literature.jsonl").open() as source:
            self.documents = [
                json.loads(line) for line in source
            ]

        texts = [
            d["title"] + " " + d["abstract"]
            for d in self.documents
        ]

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english"
        )

        self.matrix = self.vectorizer.fit_transform(
            texts
        )

    def search(self, query, k=3):
        q = self.vectorizer.transform([query])

        scores = (
            self.matrix @ q.T
        ).toarray().ravel()

        indices = scores.argsort()[::-1][:k]

        return [
            {
                **self.documents[i],
                "retrieval_score": float(scores[i])
            }
            for i in indices
            if scores[i] > 0
        ]


def main():
    retriever = LiteratureRetriever()

    cases = json.loads(
        Path("benchmarks/literature_cases.json").read_text()
    )

    results = []

    for case in cases:

        hits = retriever.search(
            case["question"]
        )

        retrieved = [
            d["source_id"].split(":")[-1]
            for d in hits
        ]

        expected = set(case["expected_sources"])

        hit = (
            bool(expected.intersection(retrieved))
            if expected else None
        )

        results.append({
            "id": case["id"],
            "type": case["type"],
            "retrieved_sources": retrieved,
            "expected_sources": list(expected),
            "hit_at_3": hit
        })

        print(
            case["id"],
            retrieved,
            "Hit@3:", hit
        )

    scored = [
        r["hit_at_3"] for r in results
        if r["hit_at_3"] is not None
    ]

    report = {
        "cases": results,
        "hit_at_3": sum(scored) / len(scored)
    }

    Path("results/retrieval_benchmark.json").write_text(
        json.dumps(report, indent=2)
    )

    print(f"\nRetrieval Hit@3: {report['hit_at_3']:.1%}")


if __name__ == "__main__":
    main()

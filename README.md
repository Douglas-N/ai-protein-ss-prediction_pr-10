# Protein Secondary Structure Prediction and Hypothesis Generation

[![Scientific Pipeline Tests](https://github.com/Douglas-N/ai-protein-ss-prediction_pr-10/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Douglas-N/ai-protein-ss-prediction_pr-10/actions/workflows/tests.yml)


**Integrating machine learning, AlphaFold and literature-grounded scientific reasoning.**

Computational research project by Douglas Norberto, PhD.

## Overview

An exploratory computational research workflow connecting
protein structure prediction with molecular oncology,
literature retrieval and experimentally testable
hypothesis generation.

The objective is to investigate how machine learning
and large language models can support scientific reasoning
while critically evaluating their limitations.

## Key results

- 8,366 training protein records after similarity filtering.
- 59,811-parameter bidirectional LSTM model.
- 117,693 eligible residues evaluated in external benchmarks.
- 6.46–9.74 percentage-point improvement over the strongest baseline.
- 70.78% agreement with an AlphaFold-derived p53 reference.
- 36 local LLM inference runs across the study.
- 11 automated pipeline tests passed.

## Scientific workflow

```mermaid
flowchart TD
    A[TAPE datasets] --> B[Data quality and similarity filtering]
    B --> C[Training and validation]
    B --> D[External test datasets]
    C --> E[BiLSTM and statistical baselines]
    E --> F[External benchmark evaluation]
    D --> F
    E --> G[p53 variant predictions]
    H[AlphaFold structure] --> I[DSSP structural analysis]
    J[Scientific literature] --> K[Evidence retrieval]
    G --> L[Hypothesis generation]
    I --> L
    K --> L
    L --> M[Comparative LLM evaluation]
    M --> N[Critical scientific assessment]
    N --> O[Proposed experimental validation]
```

## Protein secondary structure prediction

A bidirectional long short-term memory model (BiLSTM)
implemented in PyTorch predicts secondary structure per residue.

Three classes (Q3): helix, beta strand and coil.

TAPE secondary structure datasets provide the experimental
annotations. Exact sequence overlap checks and MMseqs2
filtering precede training.

| Benchmark | Local-context baseline | BiLSTM | Improvement |
|---|---:|---:|---:|
| CB513 | 61.31% | 67.77% | +6.46 pp |
| TS115 | 63.10% | 70.55% | +7.45 pp |
| CASP12 | 59.10% | 68.83% | +9.74 pp |

Best validation Q3 accuracy: 68.84%.

![Benchmark comparison](figures/benchmark_comparison.png)

Additional figures:

- [Learning curves](figures/learning_curves.png)
- [Confusion matrices](figures/confusion_matrices.png)

## Molecular oncology case study: p53

Three cancer-associated substitutions were investigated
within residues 94–312.

| Variant | Biological context | Q3 class changes |
|---|---|---:|
| Y220C | Local packing and stability | 1 |
| R175H | Zinc-dependent folding | 1 |
| R273H | DNA recognition and binding | 0 |

The model identified small changes in secondary structure
probabilities. These predictions do not establish altered
thermodynamic stability, binding affinity or causal mechanisms.

## AlphaFold structural integration

The wild-type p53 AlphaFold structure was processed using
DSSP to derive secondary structure, solvent-accessible
surface area and backbone dihedral angles.

| Comparison | Residues | Q3 agreement |
|---|---:|---:|
| Complete study segment | 219 | 70.78% |
| pLDDT above 70 | 196 | 67.86% |
| pLDDT above 90 | 185 | 67.57% |

Both methods agreed on all three wild-type mutation sites.

![Integrated p53 analysis](figures/p53_alphafold_comparison.png)

This is agreement between computational approaches,
not accuracy against an experimental structure.

No mutant tertiary structures were predicted, and the impact of secondary structure changes on three-dimensional folding was not evaluated.

## Scientific AI evaluation

A local Ministral 3 8B language model was evaluated
using direct inference and retrieval-augmented generation
(RAG), with TF-IDF literature retrieval.

| Metric | Direct | RAG |
|---|---:|---:|
| Expected reference identifier hit | 0/9 | 7/9 |
| Valid structured outputs | 12/12 | 11/12 |

Retrieval Hit@3: 8/9 cases with expected references.

Reference identification is not equivalent to factual accuracy.

## Experimental hypothesis generation

Three biological questions were evaluated across
four conditions:

- Direct inference
- Literature retrieval
- AlphaFold-derived structural context
- Combined literature and structural context

The structured outputs address hypotheses, evidence,
experimental design, controls, expected observations,
falsification criteria, alternative explanations and limitations.

All 12 final outputs contained the required fields.

Preliminary AI-assisted review identified persistent
biological errors and unsupported mechanistic interpretations,
even when literature and structural evidence were supplied.

[Preliminary scientific review](results/hypothesis_review_draft.csv)

Independent human assessment remains pending.

## Reproducibility

Executed locally using Python 3.14 and PyTorch on Apple
Silicon (Metal Performance Shaders acceleration).

Python dependencies: requirements.txt.
Tested environment: requirements-lock.txt.

External tools: MMseqs2, DSSP 4.6.1 and Ollama.

See [reproducibility instructions](docs/REPRODUCIBILITY.md).

Training data and generated checkpoints are not committed.
Benchmark results, structural reference and analysis
scripts are retained.

Run automated tests:

    python -m pytest -q

## Limitations

- Lightweight research model, not a state-of-the-art predictor.
- Similarity filtering cannot exclude all remote homology.
- AlphaFold provides computational structural context,
  not experimental validation or mutant stability estimates.
- Small exploratory LLM benchmark with reused development cases.
- Structural-context prompts also include interpretation instructions.
- Proposed experiments have not been performed.
- Scientific assessments are preliminary and AI-assisted.
- Historical frontend and deployment scaffolds are not validated.

## Outlook

Extend the reproducible local workflow to AWS-based
scientific computing, enabling scalable data processing,
model training and comparative LLM evaluation.

## Data sources and references

- [TAPE benchmarks](https://github.com/songlab-cal/tape)
- [UniProt P04637](https://www.uniprot.org/uniprotkb/P04637)
- [AlphaFold p53 structure](https://www.rcsb.org/structure/AF_AFP04637F1)
- [DSSP](https://github.com/PDB-REDO/dssp)
- [Y220C stabilization](https://pubmed.ncbi.nlm.nih.gov/18650397/)
- [Zinc-dependent folding](https://pubmed.ncbi.nlm.nih.gov/33263541/)
- [DNA-contact mutations](https://pubmed.ncbi.nlm.nih.gov/23863845/)

## Technical and methodological references

### Scientific computing and machine learning

- [Python 3.14 documentation](https://docs.python.org/3.14/)
- [PyTorch documentation](https://docs.pytorch.org/)
- [Long short-term memory networks (LSTM)](https://docs.pytorch.org/docs/main/generated/torch.nn.LSTM.html)
- [Biopython documentation](https://biopython.org/wiki/Documentation)
- [MMseqs2 sequence search and clustering](https://github.com/soedinglab/MMseqs2)

### Structural biology and bioinformatics

- [AlphaFold Database: confidence and interpretation](https://www.alphafold.ebi.ac.uk/faq)
- [AlphaFold and the human proteome, Nature (2021)](https://www.nature.com/articles/s41586-021-03828-1)
- [DSSP structural assignments](https://github.com/PDB-REDO/dssp)
- [TAPE protein benchmarks](https://github.com/songlab-cal/tape)

### Language models and evidence retrieval

- [Hugging Face LLM course](https://huggingface.co/docs/course/chapter1/1)
- [Ministral 3 8B model](https://ollama.com/library/ministral-3:8b)
- [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
- [TF-IDF text representation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Retrieval-Augmented Generation, Lewis et al. (2020)](https://arxiv.org/abs/2005.11401)

## License

Project code: MIT.
Third-party data retain their original licenses.

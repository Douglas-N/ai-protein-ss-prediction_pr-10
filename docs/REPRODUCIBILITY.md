# Reproducibility

## Environment

The reported experiments were executed on Apple Silicon,
using Python 3.14, PyTorch 2.16.0 and MPS acceleration.

The dependency lock file records the tested environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

External dependencies:

- MMseqs2 20-ae60e
- DSSP 4.6.1
- Ollama with Ministral 3 8B

Platform-specific dependency adjustments may be needed
outside the tested macOS environment.

## Dataset preparation

```bash
mkdir -p data/raw data/processed results figures models

curl -fL --retry 3 \
https://s3.amazonaws.com/songlabdata/proteindata/data_raw_pytorch/secondary_structure.tar.gz \
-o data/raw/secondary_structure.tar.gz

python prepare_data.py
python audit_splits.py
python export_fasta.py
```

## Sequence-similarity filtering

```bash
mmseqs easy-search \
data/processed/train.fasta \
data/processed/heldout.fasta \
results/train_similarity.tsv \
data/processed/mmseqs_tmp_train \
--min-seq-id 0.25 -c 0.8 --cov-mode 0 \
-e 0.001 -s 7.0 --threads 6 \
--format-output "query,target,pident,alnlen,qcov,tcov,evalue,bits"

mmseqs easy-search \
data/processed/valid.fasta \
data/processed/test.fasta \
results/valid_similarity.tsv \
data/processed/mmseqs_tmp_valid \
--min-seq-id 0.25 -c 0.8 --cov-mode 0 \
-e 0.001 -s 7.0 --threads 6 \
--format-output "query,target,pident,alnlen,qcov,tcov,evalue,bits"

python filter_similarity.py
```

## Model training and evaluation

```bash
python baseline.py
python train.py
python evaluate.py
python plot_results.py
python -m pytest -q
```

Training uses the configuration stored in config.yaml.
The generated checkpoint remains local.

## p53 case study and structural integration

```bash
curl -fL --retry 3 \
https://rest.uniprot.org/uniprotkb/P04637.fasta \
-o data/raw/P04637.fasta

python case_study.py

cp data/reference/alphafold_P04637.cif data/raw/

conda create -n protein-ss-dssp -c conda-forge dssp=4.6.1 -y

conda run -n protein-ss-dssp mkdssp \
--output-format=dssp \
data/raw/alphafold_P04637.cif \
data/processed/alphafold_P04637.dssp

python alphafold_reference.py
python compare_alphafold.py
```

The reference coordinates are included because the original
AlphaFold download endpoint returned HTTP 403 during development.
They were exported from the RCSB computed structure viewer.

## AI-assisted hypothesis generation

With Ollama running locally:

```bash
ollama pull ministral-3:8b

python fetch_literature.py
python retrieval.py
python llm_benchmark.py
python evaluate_llm.py
python hypothesis_v2.py
python hypothesis_alphafold.py
python review_hypotheses.py
```

Existing inference results are preserved by the resumable
benchmark scripts. For independent replication, use a separate
working copy without the previously generated inference outputs.

The review script contains case-specific comments about
the recorded outputs. These comments must be reconsidered
if newly generated responses differ.

The published results document the observed execution.
Exact numerical reproduction across hardware, software
versions, model revisions and literature retrieval dates
is not guaranteed.

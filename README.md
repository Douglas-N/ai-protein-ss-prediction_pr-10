
# Protein Secondary Structure Prediction — ML Prototype

## Overview

An exploratory machine learning prototype investigating the prediction of protein secondary structure from amino acid sequences.

The project explores the integration of biological sequence data, neural network architectures and reproducible computational workflows.

## Current Project Status

Early-stage research and development prototype.

### Components

- PyTorch model architecture using embeddings and a bidirectional LSTM.
- Preliminary dataset-loading module.
- Demonstrative training script.
- Evaluation script scaffold.
- YAML-based configuration.
- Preliminary Docker configuration.
- React frontend concept.
- Proposed Flask API integration.

### Limitations

- The current training script uses randomly generated inputs and labels for demonstration purposes.
- Biological sequence encoding and residue-level annotation are not yet implemented.
- The current model produces sequence-level classification outputs rather than residue-level secondary structure predictions.
- Dataset compatibility requires verification.
- Scientific validation and performance benchmarking have not been completed.
- The container configuration and proposed deployment architecture have not been fully tested.

No validated prediction accuracy is currently reported.

## Technologies

Python, PyTorch, Hugging Face Datasets, YAML, Docker, React and Git.

## Next Development Steps

1. Validate the dataset and secondary structure annotations.
2. Implement amino acid tokenisation and sequence padding.
3. Develop residue-level classification.
4. Establish independent training, validation and test datasets.
5. Calculate reproducible performance metrics.
6. Test containerisation and API integration.

## License

MIT

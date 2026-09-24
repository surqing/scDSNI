# scDSNI

scDSNI infers gene regulatory networks from single-cell RNA sequencing data by combining developmental-stage representations, global gene-group context, and local graph topology. This repository contains only the code and data needed to reproduce one main-experiment run on the seven BEELINE datasets at the TFs+500 or TFs+1000 scale.

## Repository contents

```text
.
├── data/               # Expression, pseudotime, and fixed data splits
├── preprocess.py       # BIC-ST-GMM and feature preprocessing
├── model.py            # scDSNI model
├── train.py            # Training, validation, and testing
├── environment.yml
└── LICENSE
```

Generated `pre-processed_data.pkl` files are intentionally excluded. Run preprocessing locally before training.

## Installation

The reference environment uses Python 3.8, PyTorch 1.12.1 with CUDA 11.6, and PyTorch Geometric 2.6.1.

```bash
conda env create -f environment.yml
conda activate scdsni
```

The CUDA-enabled PyTorch build can also execute on CPU. A compatible NVIDIA driver is required for GPU execution.

## Data

Each dataset contains one pseudotime file and two subnetwork scales. Every scale includes the filtered expression matrix and fixed train, validation, and test candidate-edge splits.

| Dataset | Cells | Genes (TFs+500) | Genes (TFs+1000) |
|---|---:|---:|---:|
| hESC | 758 | 910 | 1,410 |
| hHEP | 425 | 948 | 1,448 |
| mDC | 383 | 821 | 1,321 |
| mESC | 421 | 1,120 | 1,620 |
| mHSC-E | 1,071 | 704 | 1,204 |
| mHSC-GM | 889 | 632 | 1,132 |
| mHSC-L | 847 | 560 | 692 |

The benchmark data are derived from the [BEELINE repository](https://github.com/murali-group/beeline) and its [public dataset record](https://doi.org/10.5281/zenodo.3378975). Please cite the original BEELINE publication when using these data:

> Pratapa, A. et al. Benchmarking algorithms for gene regulatory network inference from single-cell transcriptomic data. *Nature Methods* 17, 147–154 (2020).

Dataset files retain the provenance and usage terms of their upstream sources. The GPL-3.0 license in this repository applies to the scDSNI code and does not relicense third-party data.

## Preprocessing

Preprocess one dataset and scale:

```bash
python preprocess.py --cell-type hESC --num 500
```

The command fits full-covariance ST-GMM candidates with `K=2,...,20`, selects the stage count by BIC, discretizes expression into 20 bins, builds 100 gene groups, and writes `pre-processed_data.pkl` beside the selected dataset files.

Available cell types are `hESC`, `hHEP`, `mDC`, `mESC`, `mHSC-E`, `mHSC-GM`, and `mHSC-L`. The `--num` argument accepts `500` or `1000`.

## Training, validation, and testing

After preprocessing, run one experiment:

```bash
python train.py --cell-type hESC --num 500 --seed 42 --device 0
```

Use `--device -1` for CPU execution. Training validates after every epoch, applies early stopping using validation AUROC, selects the classification threshold from validation F1, and evaluates the held-out test split. AUROC, AUPRC, F1, Precision, Recall, EPR, the selected threshold, and runtime are printed to the terminal. No result file is created.

The main optional arguments are:

| Argument | Default | Meaning |
|---|---:|---|
| `--lr` | `1e-3` | AdamW learning rate |
| `--weight-decay` | `1e-5` | AdamW weight decay |
| `--train-epoch` | `200` | Maximum training epochs |
| `--batch-size` | `256` | Mini-batch size |
| `--patience` | `10` | Early-stopping patience |
| `--data-root` | `./data` | Alternative data directory |

Preprocessing caches depend on the current preprocessing implementation. Old cached files and historical result CSV files are not included.

## License

The scDSNI code is released under the GNU General Public License v3.0. See `LICENSE` for details.

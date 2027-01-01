# TCIEm6A

**We present TCIEm6A, the first deep learning framework for the prediction and *in silico* design of candidate translatable circRNAs via m6A modification at base resolution.**

TCIEm6A uses deep learning to prioritize sites on human circular RNAs (circRNAs) where N⁶-methyladenosine (m⁶A) may enhance translation. The model combines the sequence around each site with its position relative to open reading frames (ORFs) and internal ribosome entry sites (IRESs). It also incorporates protein binding, microRNA targeting, splicing and evolutionary conservation.

## Dependencies

### System

- Linux / macOS / Windows
- Python ≥ 3.11 (tested with 3.12.14)
- R 4.6.x with Bioconductor 3.23 (tested with R 4.6.1)

### Python Dependencies

The [requirements file](Model_training_and_evaluation/python/requirements.txt) pins the following versions.

| Package | Version | Purpose |
| --- | --- | --- |
| `torch` | 2.8.0 | Model construction, training and inference |
| `numpy` | 2.3.2 | Feature arrays and sample indices |
| `pandas` | 2.2.3 | Feature matrix, split assignments and results |
| `scikit-learn` | 1.6.1 | Stratified splitting, classification metrics and performance curves |
| `scipy` | 1.15.3 | Numerical routines used by scikit-learn |
| `joblib` | 1.4.2 | Parallel processing support for scikit-learn |
| `threadpoolctl` | 3.6.0 | Thread pool control for numerical libraries |
| `matplotlib` | 3.10.5 | PDF and PNG figures |

Create a virtual environment and check the installation before [training](#train-and-evaluate-in-python).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r Model_training_and_evaluation/python/requirements.txt
python -m pip check
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA available", torch.cuda.is_available())'
```

**Optional GPU acceleration.** Use a compatible NVIDIA driver and a [CUDA build of PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280). The training and evaluation scripts select CUDA when available and otherwise use the CPU. On macOS, `CUDA available False` is expected. To select a device explicitly, pass the same `--device cpu` or `--device cuda` option to both scripts.

### R Dependencies

The table lists the package versions used for the [feature extraction example](#extract-features-in-r). BiocManager installs the packages and their dependencies for your Bioconductor release.

| Source | Package | Tested version | Purpose |
| --- | --- | --- | --- |
| CRAN | `BiocManager` | 1.30.27 | Install Bioconductor packages |
| Bioconductor | `GenomicRanges` | 1.64.0 | Map sites to circRNAs and intersect genomic annotations |
| Bioconductor | `IRanges` | 2.46.0 | Represent ORF and IRES intervals |
| Bioconductor | `Biostrings` | 2.80.2 | Write FASTA sequences and read predicted coding sequences |
| Bioconductor | `GenomicScores` | 2.24.0 | Retrieve conservation scores at individual sites |
| Bioconductor | `phastCons100way.UCSC.hg38` | 3.7.1 | Provide the hg38 conservation track |

Run the following in R. The conservation package occupies about 1 GB on disk in the tested environment. The script reads scores directly from this package.

```r
options(timeout = max(3600, getOption("timeout")))
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
packages <- c("GenomicRanges", "IRanges", "Biostrings", "GenomicScores", "phastCons100way.UCSC.hg38")
BiocManager::install(packages, update = FALSE, ask = FALSE)
stopifnot(all(vapply(packages, requireNamespace, logical(1), quietly = TRUE)))
vapply(packages, function(pkg) as.character(packageVersion(pkg)), character(1))
```

### External Tools

**TransDecoder** is required only for the R example. Install [TransDecoder 5.7.1](https://github.com/TransDecoder/TransDecoder/releases) with its bundled Perl libraries and utilities. The script calls `TransDecoder.LongOrfs` to identify candidate ORFs. We tested it with Perl 5.34.1. Add the executable's directory to your `PATH` or set `TRANSDECODER_LONGORFS` to its absolute path. Check the installation in the same shell you will use for R.

```bash
perl -v
"${TRANSDECODER_LONGORFS:-TransDecoder.LongOrfs}" --version
```

**Git LFS** is needed when a Git clone contains pointers to large files. Install [Git LFS](https://git-lfs.com/) and run the commands below in the clone. Skip this step if you have an archive containing the full data files.

```bash
git lfs install
git lfs pull
```

## Data

| Dataset | RDS files | Contents |
| --- | --- | --- |
| circRNA catalogues | [Positive](Data/circrna_positive_all.rds) · [Control](Data/circrna_negative_all.rds) | 353 positive records and 3,530 controls |
| m⁶A-Atlas mappings | [Positive](Data/m6A_positive.rds) · [Control](Data/m6A_negative.rds) | 1,827 positive and 12,107 control site–circRNA pairs |
| Chromosome split | [Development](Data/circRNA_chromosome_level_train.rds) · [Test](Data/circRNA_chromosome_level_test.rds) | 1,674 development and 413 held-out circRNA records |
| Reference tracks | [IRES](Data/IRES.rds) · [RBP](Data/RBP.rds) · [miRNA](Data/miRNA.rds) · [Splicing](Data/splicing_sites.rds) | IRES intervals, protein binding sites, microRNA targets and splice-site windows |

## Extract features in R

After installing the [R packages](#r-dependencies) and [TransDecoder](#external-tools), run the [extraction script](Extract_features/R/extract_features.R) from the repository root.

```bash
Rscript --vanilla Extract_features/R/extract_features.R
```

The script predicts candidate ORFs, annotates IRES intervals and maps each site to one circRNA.

<details>
<summary>Inspect the raw features in R</summary>

```r
source("Extract_features/R/extract_features.R")
example <- readRDS("Extract_features/example_input.rds")
annotated <- annotate_circrna(example$circrna, "Data")
raw <- extract_features(example$m6a, annotated, "Data", normalize = FALSE)
raw
```

</details>

## Train and evaluate in Python

The [model](Model_training_and_evaluation/python/tciem6a.py) processes a 41-nt window centered on each site through parallel linear and convolutional branches. It combines both representations with 24 topological features and a binary ORF presence indicator. A four-head Transformer encoder, a two-layer BiGRU and a two-layer BiLSTM process the combined sequence. The classifier scores the central nucleotide.

### Run the model

With the [Python environment](#python-dependencies) active, choose a new output directory for training. Use the same directory, software environment and device for evaluation. The plotting script reads the saved results.

```bash
python Model_training_and_evaluation/python/train_tciem6a.py --run runs/random
python Model_training_and_evaluation/python/evaluate_tciem6a.py --run runs/random
python Model_training_and_evaluation/python/plot_performance.py --run runs/random
```

The [data loader](Model_training_and_evaluation/python/prepare_data.py) assigns all data to training (64%), validation (16%) and testing (20%), stratified by class.

Five training seeds (42–46) share this split. Each run retains the checkpoint with the highest validation AUROC. Evaluation starts after all five checkpoints have been selected. For a quick installation check, add `--max-epochs 1` to the training command.

### Find the results

| Path under `runs/random/` | Contents |
| --- | --- |
| `manifest.tsv`, `counts.tsv`, `config.json` | Pair assignments, class counts and run settings |
| `history/`, `weights/`, `selected.json` | Per-epoch logs, saved weights and checkpoint selections |
| `evaluation/` | Validation and test scores, per-seed metrics and a summary across seeds |
| `figures/` | ROC and precision–recall curves and training history in PDF and PNG formats |

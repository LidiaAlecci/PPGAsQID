[![python](https://img.shields.io/badge/Python-3.11.8-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org) [![pytorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org) ![Maintenance](https://img.shields.io/badge/Maintained-Yes-violet) [![License: GPLv3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

# Assessing Record Linkage Risk in Longitudinal PPG Data<!-- omit in toc -->
This repository contains the code used in the paper *Assessing Record Linkage Risk in Longitudinal PPG Data* [1].

## Table of Contents<!-- omit in toc -->
- [Project Description](#project-description)
- [Installation](#installation)
- [Datasets](#datasets)
- [Usage](#usage)
- [Pipeline Workflow](#pipeline-workflow)
  - [Pipeline Stages](#pipeline-stages)
- [Citation](#citation)
- [License](#license)
- [Reference](#reference)

## Project Description
This project investigates the privacy risks of sharing physiological data by analyzing whether photoplethysmography (PPG) signals can act as biometric quasi-identifiers. It evaluates cross-dataset record-linkage attacks using machine learning methods on longitudinal wearable data, demonstrating that PPG signals, especially when combined with auxiliary attributes, can enable record linkage and significantly compromise anonymity in publicly released datasets.

## Installation
> **Requirements:** the environments target Linux (x86-64) with an NVIDIA GPU and CUDA 12.1.
> `exact_environment.yml` contains Linux-specific builds and installs only on linux-64.
> On other systems, use `environment.yml` after removing `pytorch-cuda=12.1` and the `nvidia`
> channel, and set `device: 'cpu'` in `config.yaml` (training the SNN on CPU is much slower).

1. Clone the repository and move into it:
```bash
git clone https://github.com/LidiaAlecci/PPGAsQID.git
cd PPGAsQID
```

2. Install dependencies and create a new conda environment:

   This project provides two environment files:
   - **`environment.yml`**: Contains loosely pinned dependencies, allowing conda to resolve compatible versions. Use this for more flexibility in dependency versions.
   - **`exact_environment.yml`**: Contains exact pinned versions of all dependencies. Use this to reproduce the exact environment used for the paper.

   To create the environment, run one of the following commands:

   ```bash
   # For flexible dependency resolution
   conda env create -f environment.yml
   ```
   
   or
   
   ```bash
   # For exact reproduction with pinned versions
   conda env create -f exact_environment.yml
   ```

   Then activate it:

   ```bash
   conda activate PPGSignalsAsBiometricQuasiIdentifiers
   ```

## Datasets
1. Download the datasets:
   1. **LAUREATE Dataset**:
      1. Request the LAUREATE dataset by contacting the first author of [2].
      2. Set the variable `laureate_path` in the config file to the path of the dataset folder.
   2. **Dryad Dataset**:
      1. Download `Stress_dataset.zip` and `SurveyResults.xlsx` from https://doi.org/10.5061/dryad.5hqbzkh6f.
      2. Unzip `Stress_dataset.zip`. The pipeline expects one folder per participant, each with one subfolder per session containing the E4 files (if the sessions are provided as zip archives, extract them as well):
         ```
         Stress_dataset/
         ├── 15/
         │   ├── <session>/BVP.csv
         │   └── ...
         └── ...
         ```
      3. In `config.yaml`, set `dryad_path` to the `Stress_dataset` folder and `dryad_survey_path` to `SurveyResults.xlsx` (defaults: `data/Dryad/`).
2. Device Configuration: Set the appropriate device for PyTorch operations in the `config` file by specifying the `device` variable.

## Usage
To run the project, activate the environment and use the following command:
```bash
snakemake all -j <number_of_parallel_jobs>
```
Replace `<number_of_parallel_jobs>` with the number of jobs you want to run in parallel.

The tables and plots of the paper are already provided in [`results/`](results/).

To visualize the pipeline DAG (directed acyclic graph), you can use either of these commands:

**Rule Graph** (simplified overview of rule dependencies):
```bash
snakemake --rulegraph | dot -Tpng > simplified_dag.png
```

**Job DAG** (detailed visualization with all jobs):
```bash
snakemake --dag | dot -Tsvg > pipeline_dag.svg
```

The rule graph provides a high-level view of the workflow structure, while the job DAG shows all individual jobs and their dependencies.

For further documentation of the rules, see [RULES.md](RULES.md).

## Pipeline Workflow

The analysis follows a structured pipeline for record-linkage attack evaluation:

![Pipeline](./Pipeline.png)


### Pipeline Stages

| # | Stage | Purpose | Details |
|----|-------|---------|---------|
| 1️⃣ | **Data Preparation** | Segment and split the data | Segment data into fixed windows (e.g., 180 seconds), standardize features, generate genuine and impostor pairs, balance pairs |
| 2️⃣ | **CNN Path** | Apply CNN to raw signals | Train a CNN model on raw temporal PPG data (the Siamese Neural Network, SNN, in the paper; named `CNN` in rules and paths) |
| 3️⃣ | **XGBoost Path** | Apply XGBoost to features | Train XGBoost model on time- and frequency-domain features |
| 4️⃣ | **Model Training** | Train the models | CNN and XGBoost are trained independently on their respective inputs (raw signals or engineered features) |
| 5️⃣ | **Test Evaluation** | Compute evaluation metrics | Compute confusion matrices and metrics at the session, window, and pair levels |
| 6️⃣ | **Aggregate Metrics** | Combine results across folds | Merge CNN and XGBoost results, compute Top-k accuracy with PPG only, attributes only, and attributes combined with PPG, also when datasets A and B are close or far in time; compute user-level 95% confidence intervals with a two-way bootstrap over users and runs |
| 7️⃣ | **Final Output** | Generate outputs | Export results as CSV and LaTeX tables and generate visualization plots |

## Citation
If you use this codebase in your research, please cite the paper:

```bibtex
```

## License
This project is licensed under the [GNU License](LICENSE).

## Reference
[1] *Assessing Record Linkage Risk in Longitudinal PPG Data*.

[2] Matias Laporte, Martin Gjoreski, and Marc Langheinrich. 2023. LAUREATE: A Dataset for Supporting Research in Affective Computing and Human Memory Augmentation. Proc. ACM Interact. Mob. Wearable Ubiquitous Technol. 7, 3, Article 106 (September 2023), 41 pages. https://doi.org/10.1145/3610892


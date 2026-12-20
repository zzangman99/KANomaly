# KANomaly: Fourier-KAN-based Multi-Scale Patch Mixer for Multivariate Time Series Anomaly Detection

This repository provides the [KANomaly model](models/KANomaly.py) and scripts for the experiments below. The [reference CSV](results/TSB-AD-M_Evaluation180.csv) contains KANomaly's scores for the 180 TSB-AD-M series used in Figure 10.

| Experiment | Run after preparing the data | Metrics |
| --- | --- | --- |
| MSL, PSM, SMAP, SMD, SWaT (Tables 4 and 5) | `bash scripts/run_all.sh` | Aff-F1, Range-F1 |
| TSB-AD-M Evaluation180 (Table 8) | `bash scripts/TSB_AD_M.sh` | AUC-PR, AUC-ROC, VUS-PR, VUS-ROC |

## ⚙️ Setup

Run all commands from the repository root. We used Python 3.10.13 and PyTorch 2.1.2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The scripts use CUDA when available. To select a GPU, prefix a command with `CUDA_VISIBLE_DEVICES=0`. To run on the CPU, append `--device cpu`. Our experiments used mixed precision on CUDA. CPU runs use full precision and may produce slightly different results.

## 📦 Dataset Preparation

Download only the data you need. The repository does not include datasets or pretrained weights.

- **Five datasets.** Download the preprocessed files from [Time-Series-Library](https://github.com/thuml/Time-Series-Library) or the [dataset collection](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing). Keep the filenames and capitalization shown below.
- **TSB-AD-M.** Extract the [TSB-AD-M archive](https://www.thedatum.org/datasets/TSB-AD-M.zip). Place the 180 evaluation CSV files directly in `dataset/TSB-AD-M/`. The `evaluation` section of [tsb_ad_m.json](data_factory/tsb_ad_m.json) lists the exact filenames from the [official split](https://github.com/TheDatumOrg/TSB-AD/tree/e0975a5f7d3e65ab77e9fab24d1b5b51acda8f48/Datasets/File_List). The evaluation script does not require the Tuning20 files.

Create the relevant folders under `dataset/` at the repository root.

```text
dataset/
├── MSL/
│   ├── MSL_train.npy
│   ├── MSL_test.npy
│   └── MSL_test_label.npy
├── PSM/
│   ├── train.csv
│   ├── test.csv
│   └── test_label.csv
├── SMAP/
│   ├── SMAP_train.npy
│   ├── SMAP_test.npy
│   └── SMAP_test_label.npy
├── SMD/
│   ├── SMD_train.npy
│   ├── SMD_test.npy
│   └── SMD_test_label.npy
├── SWaT/
│   ├── swat_train2.csv
│   └── swat2.csv
└── TSB-AD-M/
    ├── 001_Genesis_id_1_Sensor_tr_4055_1st_15538.csv
    ├── 016_MSL_id_15_Sensor_tr_500_1st_780.csv
    └── ...
```

If you store the data elsewhere, use `--data_path` to point the script to the correct directory.

| Experiment | Example argument | Files the script looks for |
| --- | --- | --- |
| Five datasets | `--data_path /data` | `/data/MSL/MSL_train.npy`, `/data/PSM/train.csv`, etc. |
| TSB-AD-M | `--data_path /data/TSB-AD-M` | CSV files directly inside `/data/TSB-AD-M/` |

## 🚀 Five Datasets

### Train and evaluate

To reproduce the KANomaly results in **Tables 4 and 5**, run all five datasets with seeds 2025, 2026, and 2027. Each [dataset script](scripts/) defines the corresponding configuration from Table 3.

```bash
bash scripts/run_all.sh
```

To run one dataset, choose one of the commands below. The optional first argument sets the seed. It defaults to 2025.

```bash
bash scripts/MSL.sh
bash scripts/PSM.sh 2026
bash scripts/SMAP.sh 2027
bash scripts/SMD.sh
bash scripts/SWaT.sh
```

Each run saves the best checkpoint to `checkpoints/seed_<seed>/<dataset>_checkpoint.pth` and writes metrics to `outputs/five/seed_<seed>/<dataset>.json`. The console reports percentages. The JSON files store precision, recall, and F1 on a 0–1 scale.

### Evaluate saved checkpoints

After training, use the matching test script and seed to evaluate a single checkpoint.

```bash
bash scripts/MSL_test.sh 2025
```

To evaluate all 15 saved checkpoints, run the following command.

```bash
bash scripts/run_all.sh --mode test
```

### Selected configurations and reference results

$g$ is the number of Fourier components, $n$ is the number of Fourier-KAN layers per block, $D$ is the embedding dimension, and $P_{\mathrm{emb}}$ is the embedding dropout probability. The anomaly ratio $r$ is a percentage.

| Dataset | Batch | $g$ | $n$ | Norm | $D$ | $P_{\mathrm{emb}}$ | $r$ (%) | Aff-F1 (%) | Range-F1 (%) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MSL | 64 | 5 | 1 | IN | 32 | 0.0 | 4.0 | 71.23 ± 0.71 | 15.68 ± 0.30 |
| PSM | 64 | 5 | 2 | IN | 64 | 0.0 | 4.0 | 80.72 ± 0.93 | 55.70 ± 2.00 |
| SMAP | 64 | 15 | 1 | LN | 32 | 0.1 | 1.7 | 50.91 ± 0.08 | 9.90 ± 0.68 |
| SMD | 128 | 10 | 1 | BN | 32 | 0.0 | 0.3 | 76.65 ± 0.30 | 29.85 ± 0.94 |
| SWaT | 128 | 5 | 2 | IN | 32 | 0.0 | 0.6 | 74.56 ± 0.09 | 30.76 ± 15.56 |

## 📊 TSB-AD-M

### Run Evaluation180

The [evaluation script](tsb_ad.py) uses the configuration in [scripts/TSB_AD_M.sh](scripts/TSB_AD_M.sh) for all 180 series. Section 5.1 of the paper describes the selection criterion.

| $g$ | $n$ | Norm | Batch size | $D$ | $P_{\mathrm{emb}}$ | Max epochs | Patience |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 2 | IN | 128 | 32 | 0.0 | 30 | 3 |

To reproduce KANomaly's results in **Table 8**, run all 180 series with seeds 2025, 2026, and 2027. This trains and evaluates 540 models.

```bash
bash scripts/TSB_AD_M.sh
```

To try one series and one seed, use the exact CSV filename.

```bash
bash scripts/TSB_AD_M.sh --series 016_MSL_id_15_Sensor_tr_500_1st_780.csv --seed 2025
```

### Resume a run and find results

Run the same command again to reuse completed runs. Append `--overwrite` to recompute them.

Results are saved under `outputs/TSB-AD-M/evaluation/<config_id>/`.

| File | Contents |
| --- | --- |
| `seed_<seed>/<series>.json` | Metrics for one series and seed |
| `summary.json` | KANomaly's aggregate results for Table 8 |
| `TSB-AD-M_Evaluation180.csv` | KANomaly's three-seed mean scores for each series used in Figure 10 |

Only the full run writes the summary and CSV. Compare the generated CSV with the [KANomaly reference scores](results/TSB-AD-M_Evaluation180.csv).

## 📄 License

We intend to release this project under the MIT License upon acceptance.

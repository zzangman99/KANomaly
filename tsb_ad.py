import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from data_factory.data_loader import load_tsb_series
from exp_AD import Exp_AD, Settings, add_model_arguments
from utils.metrics import evaluate_tsb
from utils.utils import ROOT, SEEDS, print_summary, save_json, setup_device


METRICS = ["AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC"]
SPLITS = ROOT / "data_factory" / "tsb_ad_m.json"


def config_id(config):
    dropout = str(config.embedding_dropout).replace(".", "p")
    return (f"g{config.g:02d}_n{config.n}_{config.norm}_b{config.batch_size}"
            f"_d{config.d_model}_ed{dropout}")


def read_evaluation_files():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    tuning, evaluation = splits["tuning"], splits["evaluation"]
    if len(tuning) != 20 or len(evaluation) != 180 or tuning.keys() & evaluation.keys():
        raise ValueError("Expected disjoint Tuning20 and Evaluation180 file lists.")
    return evaluation


def run_series(args, series, buffer, config, seeds, device):
    path = args.data_path / series
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    key = config_id(config)
    data = None
    for seed in seeds:
        directory = args.output_dir / "evaluation" / key / f"seed_{seed}"
        target = directory / path.with_suffix(".json").name
        inputs = {
            "series": series, "seed": seed, "config_id": key, "config": asdict(config),
            "data_sha256": file_hash, "vus_buffer": buffer, "max_epochs": args.num_epochs,
        }
        if target.exists() and not args.overwrite:
            result = json.loads(target.read_text(encoding="utf-8"))
            if any(result.get(k) != v for k, v in inputs.items()):
                raise ValueError(f"Run inputs changed at {target}. Use a new output directory.")
        else:
            if data is None:
                data = load_tsb_series(path)
            print(f"evaluation  {series}  {key}  seed {seed}", flush=True)
            experiment = Exp_AD(config, data.train.shape[1], seed, device, tsb=True)
            training = experiment.train(data, epochs=args.num_epochs)
            scores = experiment.score(data.test)
            del experiment
            metrics = evaluate_tsb(data.labels, scores, buffer)
            result = {**inputs, **training, **metrics}
            save_json(target, result)
        if not all(np.isfinite(result[k]) for k in METRICS):
            raise FloatingPointError(f"Invalid metrics in {target}")
        yield result


def evaluation_summary(rows, names, seeds):
    data = pd.DataFrame(rows)
    if (data.config_id.nunique() != 1 or set(data.series) != set(names)
            or set(data.seed) != set(seeds) or len(data) != len(names) * len(seeds)
            or data.duplicated(["series", "seed"]).any()):
        raise ValueError("Expected exactly one result per series and seed.")
    series = data.groupby("series")[METRICS].mean()
    by_seed = data.groupby("seed")[METRICS].mean()
    summary = {
        "config": rows[0]["config"],
        "series_count": len(series),
        "seed_means": by_seed.to_dict(orient="index"),
        "mean": by_seed.mean().to_dict(),
        "std": by_seed.std(ddof=1).to_dict() if len(seeds) > 1 else None,
    }
    return series, summary


def main():
    parser = argparse.ArgumentParser(description="Reproduce KANomaly on TSB-AD-M Evaluation180.")
    add_model_arguments(parser)
    parser.add_argument("--data_path", type=Path, default=ROOT / "dataset" / "TSB-AD-M")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "TSB-AD-M")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--series", help="One Evaluation180 CSV filename")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="One evaluation seed")
    parser.add_argument("--overwrite", action="store_true", help="Repeat completed runs")
    args = parser.parse_args()
    if args.num_epochs < 1:
        parser.error("Use a positive epoch count.")
    config = Settings(
        args.gridsize, args.num_layers, args.norm, args.batch_size, args.d_model,
        args.embedding_dropout, args.win_size, args.patch_sizes, args.drop,
    )
    device = setup_device(args.device)
    files = read_evaluation_files()
    if args.series:
        if args.series not in files:
            parser.error("Choose an exact filename from the Evaluation180 split.")
        files = {args.series: files[args.series]}
    missing = [name for name in files if not (args.data_path / name).is_file()]
    if missing:
        parser.error(f"Missing {len(missing)} file(s), including {args.data_path / missing[0]}")
    seeds = SEEDS if args.seed is None else (args.seed,)
    print(f"{len(files)} series, {config_id(config)}, seeds {seeds}", flush=True)
    rows = []
    for name, buffer in files.items():
        rows.extend(run_series(args, name, buffer, config, seeds, device))

    series, summary = evaluation_summary(rows, files, seeds)
    if args.series is None and args.seed is None:
        destination = args.output_dir / "evaluation" / config_id(config)
        series.to_csv(destination / "TSB-AD-M_Evaluation180.csv")
        save_json(destination / "summary.json", summary)
        print(f"Saved Evaluation180 results to {destination}")
    print_summary(list(summary["seed_means"].values()), METRICS)


if __name__ == "__main__":
    main()

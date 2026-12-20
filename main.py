import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from data_factory.data_loader import load_dataset
from exp_AD import Exp_AD, Settings, add_model_arguments
from utils.metrics import evaluate_f1
from utils.utils import ROOT, print_summary, save_json, setup_device


METRICS = ("Aff-P", "Aff-R", "Aff-F1", "Range-P", "Range-R", "Range-F1")


def run(args, settings, data, seed, device):
    dataset, ratio = args.dataset, args.anomaly_ratio
    channels = data.train.shape[1]
    experiment = Exp_AD(settings, channels, seed, device)
    checkpoint = args.model_save_path / f"seed_{seed}" / f"{dataset}_checkpoint.pth"
    config = dict(dataset=dataset, seed=seed, channels=channels, **asdict(settings))
    print(f"{dataset}  seed {seed}  {device}  r={ratio}%", flush=True)
    if args.mode == "test":
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Checkpoint settings differ from this run: {checkpoint}")
        experiment.model.load_state_dict(saved["state_dict"])
        history = saved["training"]
    else:
        history = experiment.train(data, args.num_epochs)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": config, "training": history, "state_dict": experiment.model.state_dict()
        }, checkpoint)
        print(f"Saved epoch {history['best_epoch']} to {checkpoint}")

    if args.mode == "train":
        return None
    train_score = experiment.score(data.train)
    validation_score = experiment.score(data.validation)
    test_score = experiment.score(data.test)
    result = evaluate_f1(
        train_score, validation_score, test_score, data.labels[:len(test_score)], ratio
    )
    save_json(
        args.output_dir / f"seed_{seed}" / f"{dataset}.json",
        dict(config=config, training=history, r_percent=ratio, **result),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate KANomaly on five datasets.")
    parser.add_argument("--dataset", choices=("MSL", "PSM", "SMAP", "SMD", "SWaT"), required=True)
    parser.add_argument("--mode", choices=("train", "test", "both"), default="both")
    parser.add_argument("--seed", nargs="+", type=int, default=[2025])
    parser.add_argument("--anomaly_ratio", type=float, required=True, help="Anomaly ratio in percent")
    add_model_arguments(parser)
    parser.add_argument("--data_path", type=Path, default=ROOT / "dataset")
    parser.add_argument("--model_save_path", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "five")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.num_epochs < 1 or len(set(args.seed)) != len(args.seed):
        parser.error("Use a positive epoch count and distinct seeds.")
    if not 0 < args.anomaly_ratio < 100:
        parser.error("Anomaly ratio must be strictly between 0 and 100 percent.")
    settings = Settings(
        args.gridsize, args.num_layers, args.norm, args.batch_size, args.d_model,
        args.embedding_dropout, args.win_size, args.patch_sizes, args.drop,
    )
    device = setup_device(args.device)
    data = load_dataset(args.data_path / args.dataset, args.dataset)
    rows = [run(args, settings, data, seed, device) for seed in args.seed]
    if args.mode != "train":
        print(f"{args.dataset}  seeds {args.seed}  scores in percent")
        print_summary(rows, METRICS, scale=100, digits=2)


if __name__ == "__main__":
    main()

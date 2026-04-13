from __future__ import annotations

import argparse
import json
from pathlib import Path

from denoiser_project.data.manifest import build_manifest, export_manifest
from denoiser_project.data.split import make_scene_split, save_split
from denoiser_project.engine import evaluate_experiment, train_experiment
from denoiser_project.utils.config import load_yaml


def cmd_build_manifest(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    manifest_df = build_manifest(cfg)
    export_manifest(manifest_df, cfg["output_manifest"])
    print(f"Manifest entries: {len(manifest_df)}")
    print(f"Manifest saved: {cfg['output_manifest']}")

    if cfg.get("export_split"):
        split_cfg = cfg["split"]
        split = make_scene_split(
            manifest_df=manifest_df,
            train_ratio=float(split_cfg["train_ratio"]),
            val_ratio=float(split_cfg["val_ratio"]),
            seed=int(split_cfg["seed"]),
        )
        save_split(split, cfg["export_split"])
        print(f"Split saved: {cfg['export_split']}")


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    out = train_experiment(cfg)
    print(json.dumps(out, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.config)
    out = evaluate_experiment(cfg)
    print(json.dumps(out, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monte Carlo denoising CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("build-manifest", help="Build manifest from BCR root")
    p_manifest.add_argument("--config", type=Path, required=True)
    p_manifest.set_defaults(func=cmd_build_manifest)

    p_train = sub.add_parser("train", help="Train denoiser")
    p_train.add_argument("--config", type=Path, required=True)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate denoisers and baselines")
    p_eval.add_argument("--config", type=Path, required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

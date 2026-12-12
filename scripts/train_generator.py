"""Train the RNA-to-flow generator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rna2flow.cli import add_path_arguments, load_cli_config
from rna2flow.data import PairedData, load_split
from rna2flow.losses import sample_loss
from rna2flow.models import RNA2Flow


def main():
    """Train the RNA-to-flow generator and save its best validation checkpoint."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    add_path_arguments(p)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_cli_config(args)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    data = PairedData(cfg["data_dir"], cfg["pop_key"], args.device)
    split = load_split(cfg["split_path"], cfg.get("trial"))
    train_ids = [s for s in split["train"] if s in data.sample_ids]
    val_ids = [s for s in split["val"] if s in data.sample_ids]

    mean, std = data.flow_stats(train_ids)
    data.standardize_flow(mean, std)
    torch.save({"mean": mean.cpu(), "std": std.cpu()}, out / "flow_stats.pt")

    model = RNA2Flow(len(data.genes), len(data.markers), **cfg["model"]).to(args.device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    k = cfg["train"]["samples_per_step"]

    def evaluate(ids):
        """Return the mean generator loss across the specified samples."""
        model.eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(0)
            return float(
                np.mean([sample_loss(model, data, s, cfg, g).item() for s in ids])
            )

    history = []
    best = float("inf")
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        order = rng.permutation(train_ids)
        losses = []
        for i in range(0, len(order), k):
            loss = torch.stack(
                [sample_loss(model, data, s, cfg) for s in order[i : i + k]]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val = evaluate(val_ids)
        history.append({"epoch": epoch, "train": float(np.mean(losses)), "val": val})
        print(f"epoch {epoch:3d}  train {history[-1]['train']:.4f}  val {val:.4f}")
        if val < best:
            best = val
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "genes": data.genes,
                    "markers": data.markers,
                },
                out / "generator.pt",
            )

    with open(out / "generator_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

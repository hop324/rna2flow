"""Age classifier trained on real flow samples (sets of cells) from training donors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rna2flow.cli import add_path_arguments, load_cli_config
from rna2flow.data import PairedData, age_to_class, load_split
from rna2flow.models import FlowClassifier


def main():
    """Train an age classifier on real flow samples and save its best checkpoint."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    add_path_arguments(p)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_cli_config(args)
    ccfg = cfg["classifier"]
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    data = PairedData(cfg["data_dir"], cfg["pop_key"], args.device)
    split = load_split(cfg["split_path"], cfg.get("trial"))
    train_ids = [s for s in split["train"] if s in data.sample_ids]
    val_ids = [s for s in split["val"] if s in data.sample_ids]

    # reuse the generator's stats if they exist so both models see the same space
    stats_path = out / "flow_stats.pt"
    if stats_path.exists():
        stats = torch.load(stats_path)
        mean, std = stats["mean"].to(args.device), stats["std"].to(args.device)
    else:
        mean, std = data.flow_stats(train_ids)
    data.standardize_flow(mean, std)

    n_classes = len(cfg["age_bins"]) + 1
    label = {s: age_to_class(data.age(s), cfg["age_bins"]) for s in data.sample_ids}
    clf = FlowClassifier(
        len(data.markers), n_classes, ccfg["hidden"], ccfg["dropout"]
    ).to(args.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=ccfg["lr"])

    def sample_acc(ids):
        """Return mean classification accuracy across the specified samples."""
        clf.eval()
        g = torch.Generator().manual_seed(0)
        preds = [
            clf.predict_sample(data.flow_cells(s, ccfg["cells_per_sample"], g)[0])
            .argmax()
            .item()
            for s in ids
        ]
        return float(np.mean([p == label[s] for p, s in zip(preds, ids)]))

    best, history = -1.0, []
    for epoch in range(ccfg["epochs"]):
        clf.train()
        losses = []
        for batch in np.array_split(
            rng.permutation(train_ids), max(1, len(train_ids) // ccfg["batch_size"])
        ):
            logits = torch.stack(
                [clf(data.flow_cells(s, ccfg["cells_per_sample"])[0]) for s in batch]
            )
            y = torch.tensor([label[s] for s in batch], device=args.device)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val = sample_acc(val_ids)
        history.append(
            {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_acc": val}
        )
        print(
            f"epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  val acc {val:.3f}"
        )
        if val > best:
            best = val
            torch.save(
                {"model": clf.state_dict(), "n_classes": n_classes},
                out / "classifier.pt",
            )

    with open(out / "classifier_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

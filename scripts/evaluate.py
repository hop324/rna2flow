"""Evaluation for the proposal's questions:
1. UOT loss on train vs held-out donors
2. classifier agreement between real and generated flow
3. classifier accuracy against known age
plus population frequencies (via kNN "gating") and mass dropped by UOT per population.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score
from sklearn.neighbors import KNeighborsClassifier

from rna2flow.cli import add_path_arguments, load_cli_config
from rna2flow.data import PairedData, age_to_class, load_split
from rna2flow.losses import sample_loss
from rna2flow.models import FlowClassifier, RNA2Flow
from rna2flow.uot import kept_mass


def main():
    """Evaluate the generator and classifier and write sample-level results."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    add_path_arguments(p)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_cli_config(args)
    out = Path(cfg["out_dir"])
    data = PairedData(cfg["data_dir"], cfg["pop_key"], args.device)
    split = load_split(cfg["split_path"], cfg.get("trial"))
    stats = torch.load(out / "flow_stats.pt")
    data.standardize_flow(stats["mean"].to(args.device), stats["std"].to(args.device))

    ckpt = torch.load(out / "generator.pt", weights_only=False)
    gen_model = RNA2Flow(len(data.genes), len(data.markers), **cfg["model"]).to(
        args.device
    )
    gen_model.load_state_dict(ckpt["model"])
    gen_model.eval()

    cckpt = torch.load(out / "classifier.pt")
    clf = FlowClassifier(
        len(data.markers),
        cckpt["n_classes"],
        cfg["classifier"]["hidden"],
        cfg["classifier"]["dropout"],
    ).to(args.device)
    clf.load_state_dict(cckpt["model"])
    clf.eval()

    g = torch.Generator().manual_seed(0)
    ids = {k: [s for s in v if s in data.sample_ids] for k, v in split.items()}

    # 1. objective on train vs held-out
    with torch.no_grad():
        loss = {
            k: float(
                np.mean(
                    [sample_loss(gen_model, data, s, cfg, g).item() for s in ids[k]]
                )
            )
            for k in ["train", args.split]
        }

    # kNN gate trained on real labeled flow cells from training donors
    gate = None
    if data.has_pops:
        xs, ys = zip(*[data.flow_cells(s, 500, g) for s in ids["train"]])
        gate = KNeighborsClassifier(15).fit(
            torch.cat(xs).cpu().numpy(), np.concatenate(ys)
        )

    rows, freq_rows, mass_rows = [], [], []
    ot = cfg["ot"]
    for s in ids[args.split]:
        x_rna, _ = data.rna_cells(s)
        x_flow, flow_pop = data.flow_cells(s)
        with torch.no_grad():
            fake = gen_model(x_rna)

        true = age_to_class(data.age(s), cfg["age_bins"])
        rows.append(
            {
                "sample_id": s,
                "age": data.age(s),
                "true": true,
                "pred_real": clf.predict_sample(x_flow).argmax().item(),
                "pred_gen": clf.predict_sample(fake).argmax().item(),
            }
        )

        if gate is not None:
            gen_pop = gate.predict(fake.cpu().numpy())
            for pop in np.union1d(gen_pop, flow_pop):
                freq_rows.append(
                    {
                        "sample_id": s,
                        "population": pop,
                        "real": float((flow_pop == pop).mean()),
                        "gen": float((gen_pop == pop).mean()),
                    }
                )

            # how much of each real population the UOT plan leaves unmatched
            n = min(len(x_flow), 2000)
            sub = torch.randperm(len(x_flow), generator=g)[:n]
            _, kept_real = kept_mass(
                fake[:2000], x_flow[sub.to(x_flow.device)], ot["eps"], ot["rho"]
            )
            sub_pop = flow_pop[sub.numpy()]
            for pop in np.unique(sub_pop):
                mass_rows.append(
                    {
                        "sample_id": s,
                        "population": pop,
                        "kept": float(
                            kept_real[
                                torch.from_numpy(sub_pop == pop).to(kept_real.device)
                            ].mean()
                        ),
                    }
                )

    df = pd.DataFrame(rows)
    results = {
        "uot_loss": loss,
        "real_vs_gen_agreement": float((df.pred_real == df.pred_gen).mean()),
        "acc_real": accuracy_score(df.true, df.pred_real),
        "acc_gen": accuracy_score(df.true, df.pred_gen),
        "precision_real": precision_score(
            df.true, df.pred_real, average="macro", zero_division=0
        ),
        "precision_gen": precision_score(
            df.true, df.pred_gen, average="macro", zero_division=0
        ),
    }

    df.to_csv(out / f"predictions_{args.split}.csv", index=False)
    if freq_rows:
        freq = pd.DataFrame(freq_rows)
        freq.to_csv(out / f"pop_freq_{args.split}.csv", index=False)
        summary = freq.groupby("population")[["real", "gen"]].mean()
        results["pop_freq"] = summary.to_dict(orient="index")
        mass = pd.DataFrame(mass_rows).groupby("population").kept.mean()
        results["kept_mass"] = mass.to_dict()

    with open(out / f"eval_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

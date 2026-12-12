"""Generate synthetic paired RNA and flow data."""

import argparse

from rna2flow.data import make_donor_split
from rna2flow.synthetic import simulate


def main():
    """Generate synthetic paired data and a donor-level split."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--donors", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = simulate(args.out, n_donors=args.donors, seed=args.seed)
    split = make_donor_split(out / "samples.csv", out / "split.json", seed=args.seed)
    print(
        f"wrote {out}: " + ", ".join(f"{k}={len(v)} samples" for k, v in split.items())
    )


if __name__ == "__main__":
    main()

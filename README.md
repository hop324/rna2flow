# rna2flow

CPSC 4844 final project: generating flow cytometry profiles from paired scRNA-seq.

RNA and flow are paired by **sample** (donor + timepoint), not by cell. A conditional generator
maps each RNA cell (plus noise) to a flow marker profile. It is trained by matching the generated
cloud to the real flow cloud with a debiased **unbalanced Sinkhorn divergence**, which lets
populations lost in one assay be dropped rather than forced. A separate set-level MLP
classifies donor age from flow samples. We use it to compare real and generated data.

Main dataset: Allen Institute Immune Atlas (Gong et al., *Nature* 2025), PBMCs from 300+ healthy
donors aged 25–90 with flow, scRNA-seq and proteomics.

## Layout

```
src/rna2flow/
  uot.py         unbalanced sinkhorn (log domain), divergence, kept-mass diagnostic
  models.py      RNA2Flow generator, FlowClassifier
  losses.py      pooled + per-population (equal weight) UOT loss
  data.py        PairedData loader, donor-level splits
  synthetic.py   toy paired data with age-dependent composition
scripts/
  make_synthetic.py   build toy dataset + split
  prepare_rna.py      raw counts h5ad -> normalized HVG h5ad
  prepare_allen.py    Allen: match draws, donor split, normalized HVG rna.h5ad
  prepare_allen_flow.py  Allen: labeled events -> flow.h5ad
  prepare_flow.py        FCS files -> arcsinh h5ad
  train_generator.py
  train_classifier.py
  evaluate.py
configs/
  default.yaml   full settings
  quick.yaml     small run for checking the pipeline
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,prep]"
```

## Quick run on synthetic data

```bash
python scripts/make_synthetic.py
python scripts/train_generator.py --config configs/quick.yaml
python scripts/train_classifier.py --config configs/quick.yaml
python scripts/evaluate.py --config configs/quick.yaml
pytest
```

The synthetic data drops 80% of plasmablasts from RNA, so a working model should
under-generate them. That is the rare-population failure mode from the proposal.

## Data format

Everything goes in one directory (`data_dir` in the config):

| file | contents |
|---|---|
| `rna.h5ad` | log-normalized expression; `obs`: `sample_id`, `donor_id`, optional `population` |
| `flow.h5ad` | transformed marker intensities (arcsinh for FCS; as released for Allen); `obs`: `sample_id`, `donor_id`, optional `population` |
| `samples.csv` | `sample_id`, `donor_id`, `age` |
| `split.json` | `{"train": [...], "val": [...], "test": [...]}` sample ids, split by donor |

`population` labels must use the same names in both modalities for the per-population loss
and the gating evaluation. Make the split with `rna2flow.data.make_donor_split`.

## Evaluation (`scripts/evaluate.py`)

1. UOT loss on training vs held-out donors
2. Agreement between classifier predictions on real vs generated flow
3. Accuracy / precision against known age class
4. Population frequencies, real vs generated (generated cells gated with a kNN fit on labeled real cells)
5. Fraction of each real population's mass kept by the UOT plan (low means the loss is dropping it)

## Knobs worth tuning

- `ot.rho`: marginal relaxation. Too small and the model discards hard-to-match cells.
  Check `kept_mass` in the eval output.
- `ot.eps`: entropic blur. The cost is mean squared distance per standardized marker.
- `train.per_pop_weight`: weight of the equal-weight per-population loss.

## TODO

- [ ] Get Allen Immune Atlas access and write the loaders for its file layout
- [ ] Match flow gating labels to RNA cell type labels
- [ ] Sweep `rho` and check what dropped cells look like (debris/doublets vs real subpopulation)
- [ ] Find a second paired flow + scRNA dataset
- [ ] Proteomics comparison (auxiliary eval)

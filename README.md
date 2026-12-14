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
  transfer_flow_labels.py   post-training RNA weights for labeled flow classes
configs/
  default.yaml   full settings
  quick.yaml     small run for checking the pipeline
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,prep]"
```

### Docker

Build the image with CUDA 12.4 PyTorch and the preparation and test dependencies:

```bash
docker build -t rna2flow:local .
docker run --rm -it --gpus all --mount type=bind,source="$(pwd)",target=/app rna2flow:local
```

The bind mount keeps data and outputs on the host. GPU access requires the NVIDIA
Container Toolkit and a compatible NVIDIA driver. To use a specific GPU instead
of all GPUs, replace `--gpus all` with `--gpus '"device=6"'` (using the desired
device number).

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

## Multiple Allen trials

From the project directory, pass the raw data, processed-data and output paths:

```bash
./shells/run_trials.sh --trials 5 --raw-dir /path/to/allen \
  --data-dir /path/to/processed --out-dir /path/to/results
```

The shell script starts `rna2flow:local` with Docker and runs the Python workflow
inside it. Set `DOCKER_IMAGE` in the script to use another image. It mounts the
project, the selected raw inputs, and the processed-data and output directories;
outputs are written with the invoking user's UID and groups. Set `DATA_DIR` and
`OUT_DIR` in the script or pass their options, even if the config names them.
Use `--config` for another configuration and `--split-path`
to choose the shared split JSON location. The individual raw input paths can
instead be supplied with `--rna-file`, `--flow-fractions`, and `--flow-events`.
Alternatively, edit the settings at the top of `shells/run_trials.sh`, including
`TRIALS` and the paths, and run it without arguments. An optional `GPU` setting
selects the host GPU (for example, `6`); that GPU appears as `cuda:0` inside
the container. An empty `GPU` exposes all GPUs. Command-line options override
the edited settings. `TRIALS` must be set in the script or passed explicitly.
Relative paths are resolved from the invoking directory.
To run from elsewhere, invoke the shell script by its path.

Each trial randomly splits donors within the configured `age_bins` classes into
train, validation, and test sets, selects
10,000 HVGs by default using only that trial's training donors, trains both models, and evaluates
the test set. The config seed plus the trial number makes the runs reproducible;
random splits can coincide and results across trials are not independent. Both
models use the same donor split. Each age class must contain at least three
donors, and all samples from a donor must fall in the same class; otherwise the
workflow fails rather than silently mixing classes. Within each class, validation
and test each receive at least one donor, with remaining donors in training.
Use `--n-hvg` to change the gene count and `--help` for split fractions, cell
limits, and device options. Standalone `prepare_allen.py` retains its unstratified
default; pass `--age-bins 45` to request age-stratified splits.

By default, splits are stored together in `<data-dir>/trials/split.json`, keyed
by `"0"` through `"4"` in this example. Processed data and results are isolated
under `<data-dir>/trials/<trial>/` and `<out-dir>/trials/<trial>/`.
Each results directory contains a `config.yaml` that can be used to rerun
evaluation or label transfer for that trial. Existing trial outputs are not
overwritten; choose new paths to start another run.

The generator, classifier, evaluation, and label-transfer scripts also accept
`--data-dir`, `--split-path`, and `--out-dir` to override paths in `--config`.
The Allen preparation scripts accept the raw-file overrides above in addition
to `--raw-dir` and `--out-dir`. The previous `--allen-dir` spelling remains
available as an alias.

## Data format

Everything goes in one directory (`data_dir` in the config):

| file | contents |
|---|---|
| `rna.h5ad` | log-normalized expression; `obs`: `sample_id`, `donor_id`, optional `population` |
| `flow.h5ad` | transformed marker intensities (arcsinh for FCS; as released for Allen); `obs`: `sample_id`, `donor_id`, optional `population` |
| `samples.csv` | `sample_id`, `donor_id`, `age` |
| `split.json` | `{"train": [...], "val": [...], "test": [...]}` sample IDs, split by donor; trial runs instead map trial numbers to splits |

`population` labels must use the same names in both modalities for the per-population loss
and the gating evaluation. Make the split with `rna2flow.data.make_donor_split`.

## Evaluation (`scripts/evaluate.py`)

1. UOT loss on training vs held-out donors
2. Agreement between classifier predictions on real vs generated flow
3. Accuracy / precision against known age class
4. Population frequencies, real vs generated (generated cells gated with a kNN fit on labeled real cells)
5. Fraction of each real population's mass kept by the UOT plan (low means the loss is dropping it)

## RNA distributions associated with flow classes

After training, transfer the real flow cell labels back to the RNA cells in
each paired sample:

```bash
python scripts/transfer_flow_labels.py --config configs/quick.yaml --split test --draws 10
```

For all Allen trials and all their samples, use the base configuration and the
same processed-data and output roots used for `run_trials.py`:

```bash
python scripts/transfer_flow_labels.py --config configs/allen.yaml --all-trials \
  --data-dir /path/to/processed --out-dir /path/to/results --device cpu
```

Alternatively, run `./shells/transfer_flow_labels.sh` to use Docker with the
paths and GPU configured at the top of the script. It defaults to all trials
and samples, and accepts `--data-dir`, `--out-dir`, `--split-path`, `--config`,
and the Python script's other options. For example, pass `--device cpu` to run
without exposing a GPU. The processed-data and output directories and split file
must already exist; the default split path matches `shells/run_trials.sh`.

Trials are read from `<data-dir>/trials/split.json` (or `--split-path`). Each
uses its own prepared RNA/flow data, saved model, flow statistics and settings;
the output is `<out-dir>/trials/<trial>/rna_flow_class_weights_all.csv`. The
multi-trial mode defaults to each trial's configured `pop_key` (the harmonized
`population` labels for Allen). Use `--label-key flow_label_raw` to select the
original flow labels instead. It fails on missing trial inputs, unlisted samples,
or existing output files; it does not overwrite prior results. For a single
trial, pass its saved `config.yaml`; its default is also the configured `pop_key`.
All splits are included by default; `--split test` limits a single-trial run.

The script uses the saved generator and flow standardization, with independent
generator noise draws, and computes a separate unbalanced OT coupling to the
sample's labeled real flow cells for each draw. It does not use a kNN gate.
Flow labels must be present in the selected label column. Features and
their order must match the checkpoint. Use `--sample-id` (repeatable) to select
samples, `--output` to set the output path, and `--device` to select CPU or GPU.
The output is not overwritten if it already exists.

The CSV has one row per RNA cell and flow class, including `cell_id`,
`sample_id`, `donor_id`, `flow_class`, `class_mass`, `relative_mass`, and
`class_weight`. `class_mass` is the mean transported mass to that class,
relative to the cell's initial mass; `relative_mass` is its sum across classes.
For a class's RNA distribution, use `class_mass` as the cell weight and
normalize within that class, preferably within donor before combining donors.
`class_weight` is `class_mass / relative_mass` and sums to one per cell, but
can look confident even when little mass was transported. Unbalanced OT mass
can exceed one; inspect low `relative_mass` rather than treating it as a
probability. Classes absent from a sample receive zero mass.

These are model-dependent associations, not observed cell pairs. The analysis
uses the selected samples' labeled flow data, including test labels when
`--split test` is selected; it is not an independent test of label prediction.
The transport calculation uses a full RNA-by-flow cost matrix for each sample
and draw, so large samples may require substantial memory and computation.

## Topology comparison

`scripts/run_topology.py` compares persistent homology (DTM-weighted Rips) of real and generated
flow for each test sample, next to two references computed the same way: `floor` (two halves of
the same real sample) and `other_donor` (another donor's real flow). Each comparison is run raw and
after rescaling each cloud to unit spread (`scale_free`).

```bash
pip install -e ".[topology]"
python scripts/run_topology.py --config configs/allen.yaml --all-trials \
  --data-dir /path/to/processed --out-dir /path/to/results --n-repeats 5 --max-dim 0
```

For Docker, rebuild the image after adding the topology dependencies:

```bash
docker build -t rna2flow:local .
./shells/run_topology.sh --n-repeats 5 --max-dim 0
```

The wrapper defaults to the paths configured at its top and accepts `--data-dir`,
`--out-dir`, `--split-path`, `--config`, and the topology options. When changing
the data root, also set `--split-path` to the corresponding split file. Pass
`--device cpu` to run without exposing a GPU. It runs every trial in the split
file. Existing topology directories or trial summaries cause it to stop rather
than overwrite results, including partial outputs from an interrupted run.

Without `--all-trials` it runs one model from `--config` (for example a trial's saved
`config.yaml`). Per-model outputs go to `<out_dir>/topology/`: `topology_results.csv`, bar plots
and real vs generated persistence diagrams. With `--all-trials` the trials root also gets
`topology_all_trials.csv`, `topology_by_trial.csv`, `topology_H0_top_per_sample.csv` and
per-trial bar plots. The main metric is `H0_top`: generated within floor ± SD is as good as
resampling the real assay. Keep `--dtm-mass` below the smallest population fraction.

## Simulation benchmark

Use the project's Python environment to run these notebooks:

1. Run all cells in `notebooks/synthetic_sweep.ipynb` to generate the
   paired RNA/flow datasets for RNA noise and plasma-cell depletion.
2. Open `notebooks/benchmark_synthetic.ipynb`, set `RUN_TRAINING = True`,
   and run all cells to train and evaluate PCA–linear UOT and RNA2Flow.
3. To redraw plots from saved results, set `RUN_TRAINING = False`
   and rerun the benchmark notebook.

Data are saved in `synthetic_sweep/`; results and figures are saved in
`runs/synthetic_benchmark/`. Matching completed runs are reused.


## Allen Immune Atlas Dataset
Head to the Allen Immune Atlas downloads page: https://apps.allenimmunology.org/aifi/insights/dynamics-imm-health-age/downloads/
Download the following datasets (B cell + plasma cells) to run biological validation:
- scRNA: `sound_life_b_plasma.h5ad`
- Flow cytometry: `sound-life_bcell_labeled-events.csv.gz`
- Flow cytometry population abundances: `sound-life_bcell_population_fractions.csv`	

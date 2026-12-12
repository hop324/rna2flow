# Simulation benchmark: PCA–ridge versus RNA2Flow

Proposed protocol; no benchmark results or baseline implementation are included here.

**1. Scientific question and recommended starting point**

Does RNA2Flow recover held-out donors' flow distributions better than a regularized linear map from RNA, and when does that advantage appear? Separate prediction of average marker expression from recovery of population frequencies, within-population variation, and marker dependence.

Start with a flow-noise sweep at six populations, matched assay compositions, and the existing nonlinear observation model. Add a population-count sweep afterward. Treat RNA population depletion and the strength of nonlinearity as separate experiments. Combining all these factors immediately would make a performance gap difficult to interpret.

**2. What the current repository already provides**

| Component | Current behavior | Consequence for this benchmark |
|---|---|---|
| [`synthetic.py`](../src/rna2flow/synthetic.py) | 60 donors, two timepoints, six fixed populations, 30,000 genes, 20 markers, latent dimension 10 | Reuse the file format and donor structure; parameterize the hard-coded biology |
| Synthetic pairing | Each sample shares composition across assays, but RNA and flow independently draw cells and latent states | These are sample pairs; there are no corresponding cell rows |
| RNA observation | Poisson counts from exponentiated/clipped latent projections, followed by library normalization and log1p | A linear latent projection alone does not make the observed RNA-to-flow map linear |
| Flow observation | Exponential/tanh observation model, population-specific marker offsets, Gaussian intensity noise with SD 30, then arcsinh | Several sources of difficulty are currently mixed together |
| Population depletion | Plasmablast sampling weight multiplied by 0.2 in RNA only | Disable for the initial benchmark; retain as a distinct stress test |
| [`data.py`](../src/rna2flow/data.py) | Donor-level train/validation/test split, approximately 70/15/15 | Keep every donor's timepoints together for every method |
| [`train_generator.py`](../scripts/train_generator.py) | MLP encoder/decoder with noise, train-only flow standardization, validation checkpoint selection | Existing nonlinear comparator; it currently receives RNA genes directly, without PCA |
| [`losses.py`](../src/rna2flow/losses.py) | Pooled UOT plus optional equally weighted per-population UOT | Default training uses population labels from both assays |
| [`evaluate.py`](../scripts/evaluate.py) | UOT, age classification, training-flow kNN gates, population frequencies, transported mass | Useful foundation; add direct distribution metrics and a shared prediction interface |

The variable called `protein_only` is a fixed population-specific offset, not independent per-cell noise. It can be predictable when RNA identifies the population. Add an independent residual if the goal is to vary irreducible protein uncertainty.

**3. Define the ridge baseline using the available pairing**

Fit PCA to individual RNA cells from training donors only, using a fixed gene list. Let `u_si` be the resulting, training-standardized PC scores of RNA cell `i` in sample `s`; let `y_sj` be standardized transformed flow markers. Do not fit PCA separately for each sample or assay.

Use the following baselines, clearly recording which training information each receives:

| Model | Fitting observations | Purpose |
|---|---|---|
| Training reference | Average training-sample flow mean; optionally a balanced pool of training flow cells | Minimum control for mean prediction and unconditional distribution generation |
| PCA–ridge on sample means | One paired RNA-PC mean and flow-marker mean per training sample | Primary baseline requiring only sample pairing |
| PCA–ridge on sample/population means | One paired centroid per eligible `(sample, population)` | Label-assisted comparator for the default per-population RNA2Flow loss |
| Affine PCA–UOT, optional | Cell clouds, using the same UOT objective and label setting as RNA2Flow | Separates nonlinear architecture from the choice of training objective; this is not ordinary ridge |
| Cell-paired PCA–ridge, separate experiment | True simulated `(RNA cell, flow cell)` pairs | Supervised reference when genuine cell pairing is generated |

For sample-mean ridge, calculate

```text
u_bar_s = mean_i u_si
y_bar_s = mean_j y_sj

(B, b) = argmin sum_s w_s ||y_bar_s - (u_bar_s B + b)||²
                  + alpha ||B||_F²
```

Use an unpenalized intercept and normalize weights to sum to one. Give donors equal total weight, dividing that weight among their samples. Match the implementation's penalty convention: scikit-learn Ridge minimizes a weighted sum of squared errors plus its L2 penalty. It supports multiple marker targets and observation weights directly; a separate estimator wrapper per marker is unnecessary. [Ridge reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html).

At test time, the same affine map can produce a candidate cloud:

```text
y_hat_si = u_si B + b
```

Its mean equals the prediction from `u_bar_s`. However, fitting means does not identify the true cellwise relationship or guarantee recovery of within-population covariance. Report distribution performance as an additional empirical test of this extension. Never create regression pairs by matching row numbers, randomly pairing cells, or sorting each marker independently.

For the label-assisted version, replace sample means with sample/population means and fit one shared affine map. Within each donor, distribute weight equally across eligible samples and populations. Initially require at least 20 full-dataset cells in each assay per centroid; save eligibility counts and report exclusions. Test population labels are unnecessary for prediction. Use no label one-hot inputs or separate population-specific maps in this linear baseline.

Compare sample-mean ridge with RNA2Flow trained with `per_pop_weight=0`. Compare centroid ridge with RNA2Flow using the per-population term. Report both comparisons separately; their supervision differs. A conditional generator trained on all cells also uses more distributional information than a centroid fit, which should be stated when interpreting a gap.

Optionally add ridge plus zero-mean residual draws as a sensitivity analysis. For genuinely paired training cells, use cross-fitted prediction residuals. For sample-paired data, cell residuals are unavailable: a shrunk positive-semidefinite estimate of `Cov(real flow) - Cov(ridge predictions)` is only a moment-matching heuristic. Tune it on validation donors and label it separately; sample-mean residuals are not cell-level residuals.

**4. Preprocessing, tuning, and comparable inputs**

- Reuse already normalized/logged synthetic RNA without normalizing it twice. If selecting HVGs, select them on training donors only. `prepare_allen.py` already follows this split-first pattern; generic `prepare_rna.py` currently selects genes before an explicit donor split.
- Fit centered PCA on a fixed number of RNA cells per training sample. Default to no per-gene variance scaling; then standardize retained PC scores with training-cell statistics before ridge. PCA centers features but does not automatically scale them. [PCA reference](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
- Tune PC count in `{5, 10, 20, 50}` and `alpha` in `{1e-4, 1e-3, ..., 1e3}`, dropping dimensions unsupported by the data. Record training centroid design rank and singular values: many cells do not imply many independent regression observations.
- Choose ridge hyperparameters by donor-averaged validation marker-mean MSE, using sample means or eligible population means according to the variant. Use the same predeclared validation rule throughout a sweep. Keep the existing validation-loss checkpoint rule for RNA2Flow and state the different training objectives.
- Fit RNA/PC/flow transformations only on training donors and reuse them unchanged for validation and test. Ordinary rowwise cross-validation on cells would leak donors. [Preprocessing leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
- Report the existing gene-input RNA2Flow model as the main method. Add RNA2Flow trained on exactly the same PCs for a focused representation control. If comparing several PC counts for that model, select on validation donors with a declared search budget.
- Share flow scaling, feature order, donor splits, evaluation cells, and metric settings across methods within a condition. Do not supply donor age as an input to the translation models.

**5. Simulation model and controlled sweeps**

Preserve sample-level pairing. A useful extension of the current latent model is

```text
population c ~ Categorical(pi_s)
z = population_center[c] + donor_shift[d] + sample_shift[s] + within_cell_noise
RNA = current count-generation and preprocessing pipeline(z)
flow_signal = h_gamma(z) + population_marker_offset[c]
flow = flow_signal + independent_marker_noise
```

RNA and flow independently sample cells from this shared sample distribution. Shared donor/sample shifts must be drawn once and reused across modalities, with a documented fixed magnitude. They provide continuous sample variation beyond changing mixture weights. In the present simulator, most systematic donor variation is composition; mean regression may otherwise constrain only the subspace spanned by population centers. With `K` fixed centers, that subspace has dimension at most `K-1` after centering, regardless of the number of sampled cells.

Keep the existing observation model as a recognizable nonlinear reference. For a clean noise sweep, add noise in transformed flow space:

```text
y_m = y_signal_m + sigma * signal_scale_m * epsilon_m
epsilon_m ~ Normal(0, 1)
```

Obtain `signal_scale_m` from a fixed, independent noiseless simulator calibration set, never the held-out evaluation donors. This defines noise relative to signal and avoids changing noise through the nonlinear arcsinh transform. Retain raw-intensity noise as a later assay-realism check.

| Experiment | Proposed levels | Hold fixed | Question |
|---|---|---|---|
| Primary: flow noise | `sigma = 0, 0.25, 0.5, 1, 2` | `K=6`, RNA noise, total cells, no depletion, nonlinear observation map | How does independent target uncertainty affect means and distributions? |
| Secondary: population count | `K = 2, 4, 6, 8, 12` | Moderate flow noise, latent dimension, total cells, no depletion | How does mixture complexity affect performance at fixed sampling effort? |
| Depletion stress test | Rare-population RNA multiplier `r = 1, 0.5, 0.2, 0` | `K=6`, one rare population, moderate noise | What happens when assay compositions disagree or a population disappears? |
| Nonlinearity control | Linear, intermediate, current nonlinear map | Noise, composition, cell budget | Is the advantage attributable to nonlinear mapping? |
| Later: RNA noise | Count-depth multipliers `1, 0.5, 0.25` | Flow noise, composition | How sensitive is translation to noisy inputs? |

Begin the first two sweeps with approximately balanced populations and varied sample compositions. Parameterize a general `K`-population frequency model instead of truncating the six biological names and age slopes. Reserve the 2% rare population and age-dependent biological frequencies for the six-population stress test. If age classification is retained for varying `K`, explicitly construct and audit an age-composition relationship of comparable strength; otherwise leave that secondary endpoint out of the `K` sweep.

Use a fixed latent dimension (initially 10), fixed loadings per simulator seed, and a common pool of population centers across `K` conditions. Audit nearest-center separation and observed marker separability; adding centers can increase overlap as well as population count. At fixed total cells, larger `K` also reduces cells per population. Report both effects, and optionally repeat a reduced sweep with fixed cells per population, clearly identifying its larger total cell budget.

For the nonlinearity control, distinguish latent linearity from observed linearity. A decisive sanity check uses continuous RNA inputs with a flow conditional mean that is exactly affine in a retained RNA subspace, with no depletion and independent additive target noise. In that setting ridge should perform well on mean prediction. Merely replacing `tanh` in the current simulator does not ensure this after count sampling, normalization, and log transforms. Retain the realistic count model as a separate setting. Intermediate flow maps can interpolate variance-matched linear and nonlinear latent readouts, but that alone does not establish observed-space linearity.

If true cell pairing is desired, generate an additional dataset in which each `(x_i, y_i)` shares the exact same latent cell state and a `pair_id`. Train ridge directly on those pairs and compare with a supervised MLP on the same pairs. An RNA2Flow model trained only on cell clouds can also be evaluated there, but the extra supervision given to ridge must be explicit. This reference is not a guaranteed performance upper bound.

**6. Practical run protocol**

1. Pilot with 60 donors, two timepoints, 2,000 genes, 20 markers, latent dimension 10, and fixed budgets of 1,000 RNA and 2,000 flow cells per sample. Use the existing approximately 70/15/15 donor split. Keep gene count fixed across conditions; the current 30,000-gene dense default makes simulation and PCA much more expensive.
2. Run the zero-noise linear sanity check and one nonlinear condition before launching a sweep. Verify that the mean baseline is beaten when signal is learnable, scaling is reversible, and test donors never enter fitted transformations.
3. Run five independent simulator seeds for the five-level noise sweep. Within each seed, retain the same loadings, donors, split, and underlying signal across noise levels; use independent named RNG streams for noise, cells, composition, and model initialization. Reusing a single seed with the current single RNG stream is insufficient to preserve all these quantities when dimensions or sampling change.
4. Run the population-count sweep next, reusing its six-population anchor only if all settings and random streams truly match. Avoid a full noise-by-population factorial initially. With five dataset seeds, each five-level sweep requires 25 datasets before accounting for reusable anchors.
5. For each dataset, tune ridge on validation donors and train each neural variant under a fixed search budget. Use three neural initializations if feasible; distinguish initialization variability from variation between simulated datasets. Lock the protocol before viewing test results.
6. Increase donor count, rather than only cells per donor, if validation selection is unstable. At 60 donors, the approximately nine validation donors and nine test donors limit precision. Check age-class coverage before relying on classifier accuracy.

Store full-dataset centroids for ridge rather than training minibatch means. For neural training, reuse the existing cell budgets initially, but audit rare-population coverage. In the default depleted setting, expected RNA plasmablast frequency is approximately `0.004 / 0.984 = 0.0041`: only about one cell per 256-cell batch or two per 512-cell batch. The per-population loss requires at least five cells in both modalities and will often skip this population. Log inclusion rates; if using stratified population batches, apply the same policy to relevant neural comparisons and keep natural frequencies for the pooled objective and evaluation.

For depletion, report that a map producing one equally weighted flow event per RNA cell inherits an input composition constraint if it preserves population identity. A neural map can instead reassign cells, so under-generation is a hypothesis, not a guaranteed outcome. At `r=0`, success cannot establish recovery of a missing population's individual RNA-to-flow relationship. Distinguish population reweighting, identity changes, and distribution recovery.

**7. Evaluation and uncertainty**

All models receive the same test RNA samples and predict transformed flow-marker coordinates. Evaluate each generated cloud against the corresponding real flow sample. Never calculate rowwise cell MSE on the current independently sampled assays.

| Endpoint | Suggested metric | Interpretation |
|---|---|---|
| Average marker prediction | Per-marker and macro standardized MSE; markerwise sample-mean R² when defined | Direct target of sample-mean ridge |
| Population-specific marker prediction | Macro centroid error for eligible populations | Direct target of centroid ridge; keep mean and distribution claims separate |
| Whole flow distribution | Sliced Wasserstein distance, using fixed random projections and equal random cell budgets | Primary distribution metric independent of the training UOT objective |
| Population abundance | Macro absolute frequency error and `0.5 * sum_k |p_hat_k - p_k|` | Detect missing or overproduced populations; include zero predicted frequencies |
| Marker dependence and diversity | Covariance error and marker quantile errors, pooled and by population where estimable | Detect overconcentration and lost marker relationships |
| Training-objective diagnostics | Pooled UOT and per-population UOT reported separately, plus transported mass by population | Explain how the method matches or discounts difficult populations |
| Downstream utility | Real-versus-generated age accuracy and macro-F1, prediction agreement | Secondary endpoint; a correct age prediction can coexist with poor distributions |
| Truly paired reference only | Cellwise marker MSE/R², additionally against noiseless conditional targets when available | Conditional prediction quality without arbitrary cell matching |

Fit the kNN population gate and age classifier on real training flow only and freeze them. Validate gate accuracy on held-out real cells, especially for rare/overlapping populations. Use inferred gates for comparable output-frequency metrics; separately use input population labels for identity-preservation diagnostics, since those answer a different question. An empirical reference using two independent real flow draws from the same simulated sample distribution helps measure sampling and gating error.

Compute cloud metrics on, for example, 1,000 randomly sampled cells per assay using identical cell indices, projection directions, and repeat seeds across methods. Record actual counts and rare-population availability; use a larger fixed budget for a rare-population diagnostic if needed. Repeat generator draws, initially five times, and average per sample. Evaluate stochastic ridge variants with the same draw budget.

The generator draws noise using the global Torch RNG; the `torch.Generator` passed through current evaluation controls cell subsampling only. Make evaluation draws reproducible explicitly, preferably with fixed noise banks per sample. Apply the same care to validation checkpoint comparisons.

Use common noiseless calibration scales for cross-condition plots after reversing each model's training flow standardization. Otherwise increasing flow noise changes the denominator of a standardized error and can conceal deterioration. Also retain within-condition training-standardized metrics to match existing UOT diagnostics.

Average timepoints within donor before comparing methods. Report paired method differences for each simulator seed, their mean, and 95% intervals with the small number of seeds stated. A hierarchical bootstrap may resample simulator seeds and then donors within each seed, keeping methods and timepoints paired; model initializations and generated draws are nested replicates, not additional donors. Inspect seed-level results because five simulator worlds give imprecise uncertainty estimates.

**8. Interpretation and additional useful controls**

- Prefer the noise sweep first: it is easier to interpret than a changing number of populations. Separate input noise from target noise; the former removes predictive information and the latter adds uncertainty to the target.
- Include both mean and distribution endpoints. A deterministic ridge prediction may estimate means well while producing insufficient spread. Added residual noise may improve spread without improving conditional means.
- Keep balanced distribution metrics alongside UOT. A low UOT score can accompany neglect of a rare population. The current `kept_mass` values are ratios of transported to reference mass under soft marginal constraints; they need not lie in `[0, 1]`. Report them as relative transported mass rather than a calibrated fraction of cells recovered.
- A population-count sweep is also an identifiability experiment: more centers can increase the rank of centroid supervision. A ridge improvement with larger `K` may reflect richer training constraints even as mixtures become harder to resolve.
- Add a training-donor pairing shuffle as a negative control, preserving each donor's timepoints as a block. It tests dependence on correct cross-assay correspondence; a shuffled model can still learn useful unconditional flow structure.
- Consider a training-flow population-template baseline for the labeled setting: estimate flow templates from training donors and mix them using test RNA population frequencies. This checks whether a learned translator improves on copying population identity and composition; report its additional use of test RNA population labels.
- A convincing nonlinear advantage should survive the shared-PC comparison and the affine UOT control, rather than being explained entirely by different inputs, labels, or objectives.

**9. Proposed implementation deliverables**

This is an implementation sequence, not a list of files already created:

1. Extend `synthetic.py` and `make_synthetic.py` with population count, independent noise scales, depletion, observation-map choice, continuous shared sample shifts, and named seeds. Preserve current defaults as a legacy preset; save a simulation manifest and audit-only latent truth separately from learner inputs.
2. Add `src/rna2flow/baselines.py` and `scripts/train_ridge.py` for train-only PCA, PC scaling, sample/centroid regression, validation selection, and saved feature order and transformations.
3. Extend evaluation with a common `predict_cells(sample_id, draw_seed)` interface, sample-mean outputs, fixed evaluation draws, distribution metrics, gate diagnostics, and donor-level result tables. Keep population-label use explicit.
4. Add benchmark configurations and a driver that saves condition/seed manifests, timings, best hyperparameters, and run failures. Do not silently omit failed runs.
5. Export error-versus-noise and error-versus-population plots with seed uncertainty, a separate rare-population panel, and a compact table distinguishing sample-mean, centroid, affine-UOT, neural, and cell-paired supervision.

The first reviewable experiment should be the linear sanity check plus the six-population noise sweep, comparing the training reference, both applicable ridge variants, and the corresponding RNA2Flow label settings. Expand only after that establishes which failure modes require the additional experiments.

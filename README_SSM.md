# MISCH-MASCH-SSM

A recurrent-latent variant of MISCH-MASCH. It lives next to the original pipeline (`misch_masch/ssm/`, `run_ssm.py`). Shared code: `Normalizer`, `Diffusion`, the attention/MLP blocks and `EMA`. The original transformer pipeline is unchanged and still runs.

## Idea

```
context: ctx_years (=19) REAL years  ──► ESM embedding e   (CNP-style encoder and/or one-hot)
                                     └─► RNN warm-up  h_1 … h_19

for every emulated year k:
    h_k = Cell( YearEnc(Y_{k-1}),                       # all 12 months of the previous year
                Attn(q=[h_{k-1}, f_k];  k,v=[h_j, f_j], j<k),   # SDPA over all earlier latents
                ForcingEnc(f_k),  e ;   h_{k-1} )       # GRU or LSTM
    Y_k ~ DiT infilling of the 20-year window k-19 … k:
          prefix = years k-19 … k-1 (clean), year k denoised,
          month tokens of year j conditioned on h_j  (+ h_k and e globally)
```

* The **latent state is annual**: one `h_k` per year, bounded by LayerNorm.
* The **forcing has no absolute time in it**: `f_k = [GMT_k, 10·ΔGMT_k]`, where ΔGMT is 0 in the first year of a segment. There is no elapsed time, no positional encoding from the start of the record, and no cumulative integral. The original GMT encoder had all of these (sinusoidal positions counted from the first year it was given, `elapsed years`, `cumulative GMT`, `running mean`, `peak so far`). If you start that model in 1900, every one of those features differs from anything it saw in training, which is the likely reason the emulation went off the rails. Here, path dependence has to be carried by the recurrent state and by the attention over earlier latents.
* **Every emulation starts from real data.** The first `ctx_years` years come from a simulation (historical or piControl). They warm up the RNN, set the ESM embedding and serve as the first DiT prefix.

## Training

**Phase 1: teacher forcing.** Each item is a random *segment* of a simulation. It starts at year 0 with probability `p_sim_start` (0.25) and anywhere in the run otherwise. It has `ctx_years` context years plus 1…`max_target_years` (80) target years. The RNN is unrolled once over the real years, with `U(0, rnn_input_noise)` Gaussian noise added to its previous-year input. The DiT infilling loss is evaluated on `n_dit_targets` (4) random target years. Gradients from every target flow back through the whole unroll.

**Phase 2: rollout fine-tuning.** This phase starts when phase 1 reaches `max_steps` or stops early. It reloads the best phase-1 weights (kept as `best_phase1.pt`) and creates a fresh optimiser with `rollout_lr`. A fraction `rollout_prob` of batches are rollouts:

1. The real context is followed by 0…`rollout_max_warm_years` teacher-forced years.
2. The model generates `rollout_years` years itself, using `rollout_sample_steps` DDIM steps without gradients.
3. The RNN reads those generated years.
4. The loss is the infilling loss of the next real year.

The gradient goes through all RNN steps, so the recurrent state learns to stay on track when it is fed its own samples. By default the DiT prefix of the loss year stays real (`rollout_dit_context="real"`), so the target is consistent with its prefix. `"generated"` matches inference exactly but scores a real year against a generated past.
In phase 2, `best.pt` is selected on the **rollout** validation loss.

Shared guards with the original: EMA, `best.pt` on improvement, early stopping, spike abort, skipping non-finite gradients, atomic checkpoints, ESM-balanced sampling, stratified group split and per-ESM validation.

## ESM conditioning (`model.esm_mode`)

| mode | what | needs |
|---|---|---|
| `context` (default) | CNP-style encoder over the real context years: per-year MLP, mean-pooled, plus per-channel mean/std | nothing; can in principle take an unseen ESM |
| `onehot` | learned embedding per ESM | `esm_ids`, `n_esm` (the driver sets it to the number of models) |
| `both` | sum of the two | as `onehot` |
| `none` | no ESM conditioning | |

`e` initialises the RNN state, is fed to every RNN step and conditions the DiT.

**Keeping the context embedding about the ESM, not the state of the run.** Two mechanisms do this:

* **Decoupled ESM context** (`data.p_esm_ctx_other = 0.75`). In training, the ESM encoder usually sees an `esm_ctx_years` chunk from a *different* run (and position) of the same ESM. The RNN warm-up and the DiT prefix always use the segment's own context. The only useful information the embedding can add is therefore what all runs of that ESM have in common.
* **ESM-identity loss** (`train.esm_id_loss_weight = 0.1`). A linear head has to recover the ESM id from the context embedding. The validation log prints its accuracy per ESM, which shows whether the embedding actually separates models.

At inference the ESM context defaults to the `esm_ctx_years` before the start. Any longer run can be passed instead, e.g. a whole piControl, via `sample(..., esm_context=pi)` or `emulate_sim(..., esm_context=pi)`. It is cut into chunks and pooled. `SSMSampler.embed(arr)` returns per-chunk embeddings and `predict_esm(arr)` returns the head's probabilities.

**Unseen ESMs:** `python run_ssm.py --holdout-models IPSL-CM6A-LR` trains without that model, then emulates it from its own context only. This needs `esm_mode="context"`.

## Run

```bash
python tests_ssm.py                 # unit checks, ~10 s on CPU
python smoke_test_ssm.py            # end-to-end on synthetic data, ~2 min on CPU
python run_ssm.py                   # 5 ESMs, train + emulate ssp245
python run_ssm.py --models ACCESS-ESM1-5 --esm-mode onehot
python run_ssm.py --skip-train --context-start-year 50     # start 50 yr into the run
python run_ssm.py --init-from <dir>/best_phase1.pt --start-phase 2   # rollout phase only
python run_ssm.py --holdout-models IPSL-CM6A-LR                       # unseen-ESM test
```

**Cluster job:** `sbatch run_ssm_training.sh` trains on the 5 ESMs with ssp126 held out as test data, then runs `infer_ssm.py`. The training set includes ssp245 in place of ssp126.

**Inference + notebook:** `infer_ssm.py --run-name <run>` runs every emulation the notebook needs: per-ESM ensembles, the start-year robustness runs and the ESM embeddings. It writes them to `<out-root>/models/<run>/inference/`. `notebooks/ssm_inference.ipynb` only reads those files (set `RESULTS` and `MODEL` in its first cell), and plots GMT, regional annual means (tas and pr), monthly detail around the start, the seasonal cycle and ensemble spread against the ESM members. It also shows `evaluate.report`, the start-year robustness test and a PCA of the ESM context embeddings, with held-out ESMs marked, plus an overview panel of all ESMs. Set the paths in the first cell. `notebooks/make_ssm_notebook.py` regenerates it.

Python API:

```python
from misch_masch.ssm import SSMConfig, train_ssm, SSMSampler

out = train_ssm(sims, cfg, groups=groups, esm_ids=esm_ids, strata=strata,
                esm_names={0: "CanESM5", ...})
s = SSMSampler.from_checkpoint(out["best_path"], device="cuda")
ens = s.emulate_sim(sim, start_year=19, n_members=10, esm_id=0)    # (10, 116, 12*(Y-19))
ens = s.sample(context_19yr_array, gmt_future_annual, n_members=10, esm_id=0,
               area_weights=None, include_context=False)
```

`context` uses the training layout `(1 + n_tas + n_pr, 12·n)` with GMT in row 0, and column 0 is January. Only its last `ctx_years` years are used. `gmt_future` is **annual**.

## v2: regional trends and path dependence

The first 5-ESM run produced worse regional trends and weaker overshoot path dependence than the transformer model. v2 adds the following; all are config options, and the defaults are the v2 values. v1 checkpoints still load with their v1 behaviour.

| what | setting (default) | why |
|---|---|---|
| path features | `data.forcing_features` = gmt, dgmt, ema10/30/100/300, gap30/100/300, trend50, peak, below_peak | GMT moving averages are the slow-layer temperatures of a box model driven by GMT, and `gap = gmt - ema` measures disequilibrium. Together they encode ocean heat-uptake history, which is what overshoot path dependence is |
| features over the whole record | `data.features_from_record_start` (True) | The slow states start at the first year of the run. At inference, pass the run from its start (piControl or 1850); `emulate_sim` does this |
| forced-mean head | `model.forced_head` (True), `train.forced_loss_weight` (1.0) | A deterministic head predicts each year's expected field from the latent state, forcing and ESM. Its MSE loss makes regional forced trends a direct training target |
| residual diffusion | `model.residual_diffusion` (True) | The DiT only generates variability around the forced mean |
| short / noisy DiT prefix | `data.p_short_prefix` (0.3), `min_prefix_years` (1), `prefix_noise` (0.1) | Stops the DiT predicting the level by persistence from 19 clean years (damped trends) |
| long unrolls | `data.max_target_years` (250), `p_sim_start` (0.5), `n_dit_targets` (8) | Training sees the 230-year horizons that inference runs |
| truncated backprop | `train.bptt_years` (50) | Full-length forward pass, short and stable gradients |
| overshoot up-weighting | `run_ssm.py --scenario-weights` (`flat10-cdr*=2,flat10-zec*=2,ssp534-over=2,esm-1pct-brch*=2`) | Samples the runs that carry path dependence more often |
| rollout warm-up | `train.rollout_max_warm_years` (100) | Rollouts start at older RNN states |

Validation now selects on `diffusion + forced_loss_weight * forced`, so the loss values are not comparable with v1. The log shows both parts (`tf parts: diff …, forced …`).

The longer unrolls cost time: expect roughly 2-4 times v1's time per step.

### Diagnostics

`run_ssm_training.sh` now runs **ACCESS-ESM1-5 only** (`--esm-mode none`) and then:
* `infer_ssm.py --rnn-teacher-forcing` also emulates with the RNN reading the **real** years (`emu_tf`). If trends are right there but wrong in the free run, the recurrent state drifts. If they're wrong in both, the conditioning is the problem.
* a second `infer_ssm.py` on `best_phase1.pt` (in `inference_phase1/`) shows whether the rollout phase makes the model conservative.

The notebook has a **regional trends** panel. It compares emulator and ESM trends per region, and the slope tells you whether trends are damped (slope < 1). It includes the teacher-forced RNN variant and the forced-mean head's own trend.

It also has a **path dependence** panel (regional values vs GMT; the overshoot loops) and a **run comparison** panel. Put the ACCESS-only run, its phase-1 checkpoint and the old transformer's `ssp126_emulated.npy` in `COMPARE` to get trend RMSE and slope side by side.

### Starting anywhere without the run's history

The slow-state path features (GMT moving averages, peak, 50-year trend) need the GMT record since the start of the run. Two mechanisms keep the model usable when that history is missing:

* **History truncation + availability input** (`data.p_truncate_history` = 0.5, `data.history_ramp_years` = 300). Half the training segments pretend their history is unknown: the slow states are re-initialised at the segment start and the `avail` feature ramps from 0 to 1 over 300 years (it is 1 with known history). The model learns how far to trust the slow states, and `avail` never extrapolates beyond 1. The ESM encoder's chunks always use chunk-local features (`data.esm_chunk_local_features`).
* **Supervised slow-state estimator** (`model.state_estimator`, `train.state_loss_weight`). A small network predicts the slow states just before the context from the 19 context years: the regional fields (their disequilibrium fingerprint) plus GMT and the ESM embedding. In training, random starts make the target known (the truth from the full record), so it is plain supervised regression. Truncated segments are initialised with this estimate (detached) instead of naively.
  * Validation logs `state` (estimator MSE) next to `state_naive` (the "equilibrium at the first year" guess, in normalised GMT units). The estimator is only useful while `state` stays clearly below `state_naive` on validation. If validation `state` is far above the training value, it is memorising scenarios.

Runs that do **not** start from equilibrium and lack their history can be flagged with `run_ssm.py --warm-start-scenarios 'pattern,...'` (e.g. branch runs that start from a warm 1pctCO2 state without the pre-branch years). For them the slow states are always estimated, and they don't supervise the estimator. Default: none.

At inference, `sample(..., slow_state=...)` / `emulate_sim(..., slow_state=...)` has three modes:
* `"history"` (default): slow states from the GMT record you pass. `emulate_sim` passes the whole run.
* `"estimate"`: history unknown; only the context years and the future GMT are used.
* `"naive"`: history unknown, no estimate.

`run_ssm.py --slow-state` sets the mode for the test emulations. `infer_ssm.py` runs the start-year test in both history and estimate modes (`--start-test-modes`) and stores the estimator's slow state against the truth at every start. The notebook plots both modes (dashed = history unknown) and prints that table.

### Distributional ESM embedding (multi-model)

`model.esm_latent = "gaussian"` turns the context encoder into a latent neural process / β-VAE. It outputs a mean and a variance, z is sampled in training, and a KL term (`train.esm_kl_weight`) pulls z towards the prior. Use a small `model.d_esm` (4-16).
* `model.esm_prior = "standard"` means z ~ N(0, I). `"hierarchical"` uses learned per-ESM centres m_e ~ N(0, I) and a learned within-ESM scale; sampling a new ESM draws a new centre first. The hierarchical prior needs ESM ids.
* `train.esm_np_kl_weight` is the neural-process term, KL(q(z | 2 chunks) ‖ q(z | 1 chunk)). With it, posteriors tighten as more context is given.
* Set `train.esm_id_loss_weight 0` for this mode: the identity loss pulls the ESMs into separate clusters.

At inference: `sample(..., esm_sample="mean" | "posterior" | "prior")`, or pass an explicit `esm_z=`. `infer_ssm.py --prior-samples K` emulates K new ESMs per test run, and the notebook plots them against the training ESMs.

`run_ssm_multimodel.sh` is a ready 5-ESM job with this setup. Add `--holdout-models <ESM>` there to test an unseen ESM.

## Knobs worth trying first

* `data.max_target_years` sets the longest teacher-forced horizon. Longer means better long memory, at O(L²) attention memory in the RNN.
* `train.rollout_years` / `rollout_prob` / `rollout_steps` control how hard to push against exposure bias.
* `data.rnn_input_noise` is the cheap first line of defence against exposure bias.
* `model.dit_latent_mode = "target"` is the simpler conditioning, for an ablation.
* `model.rnn_type = "lstm"`.

## Cost

The RNN unroll is a Python loop over years, with attention over all earlier latents at each step. Teacher forcing costs roughly O(L) small kernels plus O(L²) attention memory per batch. Inference runs `sample_steps` DiT passes per year over a 240-month window. That is about 25k passes for 250 years, all members in one batch.

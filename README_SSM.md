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

## Knobs worth trying first

* `data.max_target_years` sets the longest teacher-forced horizon. Longer means better long memory, at O(L²) attention memory in the RNN.
* `train.rollout_years` / `rollout_prob` / `rollout_steps` control how hard to push against exposure bias.
* `data.rnn_input_noise` is the cheap first line of defence against exposure bias.
* `model.dit_latent_mode = "target"` is the simpler conditioning, for an ablation.
* `model.rnn_type = "lstm"`.

## Cost

The RNN unroll is a Python loop over years, with attention over all earlier latents at each step. Teacher forcing costs roughly O(L) small kernels plus O(L²) attention memory per batch. Inference runs `sample_steps` DiT passes per year over a 240-month window. That is about 25k passes for 250 years, all members in one batch.

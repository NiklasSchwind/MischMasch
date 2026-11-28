"""MISCH-MASCH-SSM: annual recurrent latent state + DiT infilling.

    from misch_masch.ssm import SSMConfig, train_ssm, SSMSampler

    cfg = SSMConfig()
    cfg.train.out_dir = "runs/ssm"
    out = train_ssm(sims, cfg, groups=groups, esm_ids=esm_ids, strata=strata)

    s = SSMSampler.from_checkpoint(out["best_path"], device="cuda")
    ens = s.emulate_sim(test_sim, n_members=10)          # first 19 years = context
    ens = s.sample(context_sim_19yr, gmt_future_annual, n_members=10)
"""

from .config import SSMConfig, SSMDataConfig, SSMModelConfig, SSMTrainConfig
from .data import SegmentDataset, collate_segments, forcing_features
from .model import MischMaschSSM, build_ssm
from .sample import SSMSampler
from .train import stratified_group_split, train_ssm

__all__ = [
    "SSMConfig", "SSMDataConfig", "SSMModelConfig", "SSMTrainConfig",
    "SegmentDataset", "collate_segments", "forcing_features",
    "MischMaschSSM", "build_ssm", "SSMSampler", "train_ssm",
    "stratified_group_split",
]

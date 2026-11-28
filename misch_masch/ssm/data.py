"""Data handling for MISCH-MASCH-SSM.

Same input format as the original pipeline: a list of ``(1 + n_tas + n_pr, T)``
arrays, ``T % 12 == 0``, row 0 = annual GMT repeated 12x. The shared
:class:`misch_masch.data.Normalizer` (per channel x calendar month, signed cube
root for pr) is reused unchanged.

Each simulation is stored as ``(n_years, C, 12)`` normalised blocks plus its
normalised annual GMT. A training item is a random *segment* of a simulation:

    years s .. s + ctx_years - 1          real context (RNN warm-up, ESM encoder,
                                          DiT prefix of the first target)
    years s + ctx_years .. s + L - 1      target years (teacher forcing: the RNN
                                          reads the real previous year)

The start ``s`` is the first year of the simulation with probability
``p_sim_start`` and uniform over the simulation otherwise, so the model is
trained to start an emulation anywhere -- not only at the beginning of a run.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data import Normalizer
from .config import SSMConfig, SSMDataConfig


# --------------------------------------------------------------------------
# forcing features
# --------------------------------------------------------------------------


def forcing_features(gmt_norm: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Per-year forcing features of a normalised annual GMT *segment*.

    Only depends on the segment itself (``dgmt`` is 0 in its first year), so
    the same features come out no matter where in a run the segment starts.
    Returns ``(L, len(names))`` float32.
    """
    g = np.asarray(gmt_norm, dtype=np.float32)
    cols = []
    for n in names:
        if n == "gmt":
            cols.append(g)
        elif n == "dgmt":
            dg = np.zeros_like(g)
            dg[1:] = g[1:] - g[:-1]
            cols.append(10.0 * dg)
        else:
            raise ValueError(n)
    return np.stack(cols, axis=-1).astype(np.float32)


def to_year_blocks(y_norm: np.ndarray) -> np.ndarray:
    """``(C, 12 * Y)`` -> ``(Y, C, 12)``."""
    C, T = y_norm.shape
    return np.ascontiguousarray(y_norm.reshape(C, T // 12, 12).transpose(1, 0, 2))


def from_year_blocks(y: np.ndarray) -> np.ndarray:
    """``(..., Y, C, 12)`` -> ``(..., C, 12 * Y)``."""
    *lead, Y, C, M = y.shape
    y = np.moveaxis(y, -3, -2)                     # (..., C, Y, 12)
    return y.reshape(*lead, C, Y * M)


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def check_sims(sims: Sequence[np.ndarray], cfg: SSMDataConfig, verbose: bool = True) -> None:
    assert len(sims) > 0, "empty simulation list"
    min_years = cfg.ctx_years + 1
    tas_max, pr_max, lengths = [], [], []
    for i, s in enumerate(sims):
        s = np.asarray(s)
        if s.ndim != 2 or s.shape[0] != cfg.n_rows:
            raise ValueError(
                f"sim {i}: expected ({cfg.n_rows}, T) "
                f"(1 GMT + {cfg.n_tas} tas + {cfg.n_pr} pr), got {s.shape}")
        if s.shape[1] % 12:
            raise ValueError(f"sim {i}: length {s.shape[1]} is not a multiple of 12")
        if s.shape[1] // 12 < min_years:
            raise ValueError(
                f"sim {i}: {s.shape[1] // 12} years, need at least ctx_years + 1 "
                f"= {min_years}")
        gy = s[cfg.gmt_row].reshape(-1, 12)
        if not np.allclose(gy, gy[:, :1], atol=1e-8, rtol=0):
            warnings.warn(f"sim {i}: GMT not constant within years; using the "
                          f"first month of each year")
        tas_max.append(np.abs(s[1 : 1 + cfg.n_tas]).max())
        pr_max.append(np.abs(s[1 + cfg.n_tas :]).max())
        lengths.append(s.shape[1] // 12)
    if verbose:
        print(f"[check_data] {len(sims)} simulations, {min(lengths)}-{max(lengths)} "
              f"years, {sum(lengths)} years total")
        print(f"[check_data] |tas| max = {max(tas_max):.4g}, |pr| max = "
              f"{max(pr_max):.4g}")


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------


class SegmentDataset(Dataset):
    """Random segments of whole simulations, in years.

    Parameters
    ----------
    fixed_years : if given, every segment has exactly this many years (used
                  for rollout batches, which need aligned years across the
                  batch). Simulations shorter than that are skipped.
    train       : random segments; otherwise deterministic per index (for
                  reproducible validation).

    Item ``i`` belongs to simulation ``i % n_sims``; the sampler in
    ``train.py`` weights items by simulation length and (optionally) ESM.
    """

    def __init__(
        self,
        sims: Sequence[np.ndarray],
        normalizer: Normalizer,
        cfg: SSMConfig,
        sim_indices: Optional[Sequence[int]] = None,
        esm_ids: Optional[Sequence[int]] = None,
        train: bool = True,
        fixed_years: Optional[int] = None,
        segments_per_sim: Optional[int] = None,
    ):
        d = cfg.data
        self.cfg = cfg
        self.train = train
        self.fixed_years = fixed_years
        self.seg_per_sim = segments_per_sim or d.segments_per_sim
        if sim_indices is None:
            sim_indices = range(len(sims))

        self.Y: List[np.ndarray] = []         # (n_years, C, 12) normalised
        self.G: List[np.ndarray] = []         # (n_years,) normalised GMT
        self.esm: List[int] = []
        self.source: List[int] = []           # index into the original sims
        n_short = 0
        for gi in sim_indices:
            sim = np.asarray(sims[gi])
            n_years = sim.shape[1] // 12
            need = fixed_years or (d.ctx_years + 1)
            if n_years < need:
                n_short += 1
                continue
            y = normalizer.transform_targets(sim[1 : 1 + d.n_channels], t0=0)
            self.Y.append(to_year_blocks(y))
            self.G.append(normalizer.transform_gmt(normalizer.annual_gmt(sim, d.gmt_row)))
            self.esm.append(0 if esm_ids is None else int(esm_ids[gi]))
            self.source.append(int(gi))
        if n_short:
            warnings.warn(f"SegmentDataset: skipped {n_short} simulation(s) shorter "
                          f"than {fixed_years or d.ctx_years + 1} years")
        self.n_sims = len(self.Y)
        # pool of simulations per ESM that can supply an ESM-context chunk
        self.esm_pool = {}
        for k in range(self.n_sims):
            if self.Y[k].shape[0] >= d.esm_ctx_years:
                self.esm_pool.setdefault(self.esm[k], []).append(k)

    def __len__(self) -> int:
        return self.n_sims * self.seg_per_sim

    def sim_of(self, i: int) -> int:
        return i % self.n_sims

    def n_years(self, sim: int) -> int:
        return self.Y[sim].shape[0]

    def _segment(self, rng: np.random.Generator, n_years: int):
        d = self.cfg.data
        if self.fixed_years is not None:
            L = self.fixed_years
            s = 0 if rng.random() < d.p_sim_start else int(rng.integers(0, n_years - L + 1))
            return s, L
        ctx = d.ctx_years
        s = 0 if rng.random() < d.p_sim_start else int(rng.integers(0, n_years - ctx))
        k_max = min(d.max_target_years, n_years - s - ctx)
        K = int(rng.integers(1, k_max + 1))
        return s, ctx + K

    def _esm_context(self, rng: np.random.Generator, sim: int, s: int):
        """(simulation, start year) of the chunk the ESM encoder sees.

        Default: the last ``esm_ctx_years`` years of the segment's own context.
        With probability ``p_esm_ctx_other`` (or when the own context is too
        short) a random chunk of ANOTHER simulation of the same ESM instead
        (the same simulation only if it is the ESM's only one).
        """
        d = self.cfg.data
        Le = d.esm_ctx_years
        own = s + d.ctx_years - Le
        if own >= 0 and rng.random() >= d.p_esm_ctx_other:
            return sim, own
        pool = self.esm_pool.get(self.esm[sim], [])
        others = [k for k in pool if k != sim] or pool
        if not others:                       # nothing long enough at all
            return sim, max(own, 0)
        src = others[int(rng.integers(len(others)))]
        return src, int(rng.integers(0, self.n_years(src) - Le + 1))

    def __getitem__(self, i: int) -> dict:
        sim = self.sim_of(i)
        rng = (np.random.default_rng() if self.train
               else np.random.default_rng(self.cfg.data.seed * 100_003 + i))
        s, L = self._segment(rng, self.n_years(sim))
        names = self.cfg.data.forcing_features
        y = self.Y[sim][s : s + L]
        f = forcing_features(self.G[sim][s : s + L], names)
        src, st = self._esm_context(rng, sim, s)
        Le = min(self.cfg.data.esm_ctx_years, self.n_years(src) - st)
        y_esm = self.Y[src][st : st + Le]
        f_esm = forcing_features(self.G[src][st : st + Le], names)
        if Le < self.cfg.data.esm_ctx_years:      # pad by repetition (rare)
            reps = int(np.ceil(self.cfg.data.esm_ctx_years / Le))
            y_esm = np.concatenate([y_esm] * reps)[: self.cfg.data.esm_ctx_years]
            f_esm = np.concatenate([f_esm] * reps)[: self.cfg.data.esm_ctx_years]
        return dict(
            y=torch.from_numpy(np.ascontiguousarray(y)),
            f=torch.from_numpy(f),
            y_esm=torch.from_numpy(np.ascontiguousarray(y_esm)),
            f_esm=torch.from_numpy(np.ascontiguousarray(f_esm)),
            esm_id=torch.tensor(self.esm[sim], dtype=torch.long),
            start=torch.tensor(s, dtype=torch.long),
        )


def collate_segments(batch: List[dict]) -> dict:
    """Right-pad segments to the longest one; ``valid`` marks real years.

    The RNN is causal, so padding at the end can never influence the latents
    of the valid years; DiT targets are only drawn among valid years.
    """
    L = max(b["y"].shape[0] for b in batch)
    B = len(batch)
    _, C, M = batch[0]["y"].shape
    Fn = batch[0]["f"].shape[-1]
    y = torch.zeros(B, L, C, M)
    f = torch.zeros(B, L, Fn)
    valid = torch.zeros(B, L, dtype=torch.bool)
    n_valid = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["y"].shape[0]
        y[i, :n] = b["y"]
        f[i, :n] = b["f"]
        valid[i, :n] = True
        n_valid[i] = n
    return dict(
        y=y, f=f, valid=valid, n_valid=n_valid,
        y_esm=torch.stack([b["y_esm"] for b in batch]),
        f_esm=torch.stack([b["f_esm"] for b in batch]),
        esm_id=torch.stack([b["esm_id"] for b in batch]),
        start=torch.stack([b["start"] for b in batch]),
    )

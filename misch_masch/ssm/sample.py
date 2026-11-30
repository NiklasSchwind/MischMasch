"""Autoregressive inference for MISCH-MASCH-SSM.

    context (>= ctx_years real years)  ->  ESM embedding e, RNN warm-up
    for every future year k:
        h_k  = RNN(Y_{k-1} (real or generated), attention over h_<k, f_k, e)
        Y_k  ~ DiT infilling of years k-ctx..k given the last ctx_years years
               and the latents h_{k-ctx..k}
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from ..data import Normalizer
from ..diffusion import Diffusion
from .config import SSMConfig
from .data import (_state_table, forcing_features, forcing_features_torch,
                   from_year_blocks, state_layout, to_year_blocks)
from .model import build_ssm, sample_year


class SSMSampler:
    def __init__(self, model, diffusion: Diffusion, normalizer: Normalizer,
                 cfg: SSMConfig, device="cpu", esm_names: Optional[dict] = None):
        self.model = model.eval()
        self.diffusion = diffusion
        self.norm = normalizer
        self.cfg = cfg
        self.device = torch.device(device)
        self.esm_names = {int(k): v for k, v in (esm_names or {}).items()}

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cuda", use_ema: bool = True):
        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        ck = torch.load(path, map_location=dev, weights_only=False)
        if ck.get("kind") != "mischmasch-ssm":
            raise ValueError(f"{path} is not a MISCH-MASCH-SSM checkpoint")
        cfg = SSMConfig.from_dict(ck["config"])
        model = build_ssm(cfg).to(dev)
        sd = ck["ema"] if (use_ema and ck.get("ema") is not None) else ck["model"]
        model.load_state_dict({k: v.to(dev) for k, v in sd.items()})
        diffusion = Diffusion(cfg.diffusion.n_train_steps, cfg.diffusion.schedule).to(dev)
        return cls(model, diffusion, Normalizer.from_state_dict(ck["normalizer"]), cfg,
                   dev, ck.get("esm_names"))

    def esm_id_of(self, name: str) -> int:
        inv = {v: k for k, v in self.esm_names.items()}
        return inv[name]

    # ------------------------------------------------------------------
    def _projector(self, area_weights, gmt_window_phys):
        """Force the area-weighted mean of generated tas to the prescribed GMT
        (orthogonal projection of x0 at every denoising step)."""
        n_tas = self.cfg.data.n_tas
        w = torch.as_tensor(area_weights, dtype=torch.float32, device=self.device)
        tgt = torch.as_tensor(gmt_window_phys, dtype=torch.float32, device=self.device)
        wsq = float((w ** 2).sum())
        W = tgt.numel()
        m = (np.arange(W) + self.norm.start_month) % 12
        mu = torch.as_tensor(self.norm.mu[:n_tas][:, m], dtype=torch.float32, device=self.device)
        sd = torch.as_tensor(self.norm.sd[:n_tas][:, m], dtype=torch.float32, device=self.device)

        def proj(x0):
            tas = x0[:, :n_tas] * sd + mu
            corr = (tgt[None] - (w[None, :, None] * tas).sum(1)) / wsq
            tas = tas + w[None, :, None] * corr[:, None, :]
            out = x0.clone()
            out[:, :n_tas] = (tas - mu) / sd
            return out
        return proj

    # ------------------------------------------------------------------
    def _chunks(self, arr: np.ndarray, max_chunks: Optional[int]) -> tuple:
        """Cut a (n_rows, 12*n) array into non-overlapping esm_ctx_years chunks
        (taken from the END) -> normalised (n_chunks, Le, C, 12) and forcing
        (n_chunks, Le, F) tensors."""
        d = self.cfg.data
        Le = d.esm_ctx_years
        arr = np.asarray(arr, dtype=np.float64)
        if arr.shape[0] != d.n_rows or arr.shape[1] % 12:
            raise ValueError(f"expected ({d.n_rows}, 12*n), got {arr.shape}")
        n = arr.shape[1] // 12
        if n < Le:
            raise ValueError(f"ESM context has {n} years, need >= esm_ctx_years={Le}")
        k = n // Le if max_chunks is None else max(1, min(n // Le, max_chunks))
        f_full = (forcing_features(self.norm.transform_gmt(arr[d.gmt_row, ::12]),
                                   d.forcing_features)
                  if d.features_from_record_start and not d.esm_chunk_local_features
                  else None)
        ys, fs = [], []
        for c in range(k):
            y0, y1 = n - (c + 1) * Le, n - c * Le
            a = arr[:, 12 * y0 : 12 * y1]
            ys.append(to_year_blocks(self.norm.transform_targets(a[1 : 1 + d.n_channels], t0=0)))
            fs.append(f_full[y0:y1] if f_full is not None else
                      forcing_features(self.norm.transform_gmt(a[d.gmt_row, ::12]),
                                       d.forcing_features,
                                       ramp_years=(d.history_ramp_years
                                                   if d.esm_chunk_local_features else None)))
        to = lambda x: torch.from_numpy(np.stack(x)).float().to(self.device)  # noqa: E731
        return to(ys), to(fs)

    @torch.no_grad()
    def embed(self, arr: np.ndarray, max_chunks: Optional[int] = None,
              average: bool = False) -> np.ndarray:
        """Context-encoder ("which ESM is this") embedding of every
        non-overlapping ``esm_ctx_years`` chunk of ``arr`` (training layout).
        Returns (n_chunks, d_esm), or with ``average`` the (d_esm,) embedding
        of all chunks pooled together (what ``sample(esm_context=...)`` uses). Useful to check
        whether embeddings cluster by ESM, and where a new ESM lands."""
        if self.model.ctx_encoder is None:
            raise ValueError(f"esm_mode={self.cfg.model.esm_mode!r} has no context encoder")
        Yc, Fc = self._chunks(arr, max_chunks)
        if average:
            return self.model.context_embedding(Yc[None], Fc[None])[0].float().cpu().numpy()
        return self.model.context_embedding(Yc, Fc).float().cpu().numpy()

    @torch.no_grad()
    def predict_esm(self, arr: np.ndarray, max_chunks: Optional[int] = None) -> dict:
        """Probabilities of the ESM-identity head for ``arr`` (all chunks
        pooled). Only meaningful for ESMs seen in training."""
        if self.model.esm_classifier is None:
            raise ValueError("this model has no ESM-identity head")
        e = torch.from_numpy(self.embed(arr, max_chunks, average=True)).to(self.device)
        p = torch.softmax(self.model.esm_classifier(e[None]).float(), -1)[0].cpu().numpy()
        return {self.esm_names.get(i, i): float(v) for i, v in enumerate(p)}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        context: np.ndarray,
        gmt_future: Sequence[float],
        n_members: int = 1,
        esm_id: Optional[int] = None,
        esm_context: Optional[np.ndarray] = None,
        max_esm_chunks: Optional[int] = 20,
        esm_sample: str = "mean",
        esm_z: Optional[np.ndarray] = None,
        gmt_history: Optional[Sequence[float]] = None,
        rnn_truth: Optional[np.ndarray] = None,
        slow_state: str = "history",
        steps: Optional[int] = None,
        eta: Optional[float] = None,
        seed: Optional[int] = None,
        area_weights: Optional[np.ndarray] = None,
        include_context: bool = False,
        return_forced: bool = False,
        progress: bool = True,
    ):
        """Emulate the years after ``context``.

        context     : ``(1 + n_tas + n_pr, 12 * n)`` real simulation data in the
                      training layout (GMT row + tas + pr), column 0 = January
                      (``data.start_month``). Its last ``ctx_years`` years warm up
                      the RNN and are the first DiT prefix. With path features
                      (``data.features_from_record_start``) its GMT -- plus
                      ``gmt_history`` before it, if given -- is the GMT record
                      the slow states are computed from: give the record from
                      the start of the run (emulate_sim does).
        gmt_future  : ANNUAL GMT (same units as row 0) for every year to emulate.
        esm_id      : required for esm_mode "onehot"/"both".
        esm_context : optional separate data for the ESM encoder, e.g. a whole
                      piControl run of the ESM (any length >= esm_ctx_years);
                      cut into esm_ctx_years chunks (at most ``max_esm_chunks``,
                      from the end) that the encoder pools as one long sample.
                      Default: the last esm_ctx_years of ``context``.
        esm_sample  : gaussian ESM latent only -- "mean" (posterior mean),
                      "posterior" (one draw per member from q(z | context)) or
                      "prior" (one NEW ESM per member drawn from the prior;
                      the context then only warms up the RNN and the DiT).
        esm_z       : explicit ESM latent(s), (d_esm,) or (n_members, d_esm);
                      overrides the context encoder.
        slow_state  : how the slow states (GMT moving averages, peak) are set:
                      "history"  -- computed from the GMT record given
                                    (``gmt_history`` + ``context``), assumed to
                                    start at the beginning of the run / in
                                    equilibrium (emulate_sim passes the whole run);
                      "estimate" -- history unknown: estimated from the last
                                    ctx_years context years by the state
                                    estimator; only the context and the future
                                    GMT are used;
                      "naive"    -- history unknown, no estimate (equilibrium
                                    at the first context year).
        rnn_truth   : diagnostic -- real data ``(n_rows, 12 * n_future)`` of the
                      emulated years: the RNN then reads the REAL previous year
                      instead of the generated one (the DiT prefix stays
                      generated). Shows whether a trend error comes from drift
                      in the recurrent state or from the conditioning itself.
        return_forced: also return the forced-mean head's fields (physical
                      units, same shape), if the model has one.

        Returns ``(n_members, n_tas + n_pr, 12 * n_future)`` in physical units
        (prepended by the ctx_years context years if ``include_context``), or
        ``(ensemble, forced)`` with ``return_forced``.
        """
        cfg, d = self.cfg, self.cfg.data
        ctx = d.ctx_years
        steps = steps or cfg.diffusion.sample_steps
        eta = cfg.diffusion.eta if eta is None else eta
        context_full = np.asarray(context, dtype=np.float64)
        if context_full.shape[0] != d.n_rows or context_full.shape[1] % 12:
            raise ValueError(f"context must be ({d.n_rows}, 12*n), got {context_full.shape}")
        if context_full.shape[1] // 12 < ctx:
            raise ValueError(f"context has {context_full.shape[1] // 12} years, need {ctx}")
        context = context_full[:, -12 * ctx :]
        g_fut = np.asarray(gmt_future, dtype=np.float64).reshape(-1)
        n_fut = g_fut.size
        M, C, dev = n_members, d.n_channels, self.device
        model = self.model

        y_ctx = to_year_blocks(self.norm.transform_targets(context[1 : 1 + C], t0=0))
        g_win = np.concatenate([context[d.gmt_row, ::12], g_fut])    # ctx + future years
        if slow_state not in ("history", "estimate", "naive"):
            raise ValueError(f"slow_state={slow_state!r}")
        f_all = None
        if not d.features_from_record_start:
            f_all = forcing_features(self.norm.transform_gmt(g_win), d.forcing_features)
        elif slow_state == "history":
            hist = np.asarray(gmt_history if gmt_history is not None else [], np.float64)
            g_rec = np.concatenate([hist, context_full[d.gmt_row, ::12], g_fut])
            f_rec = forcing_features(self.norm.transform_gmt(g_rec), d.forcing_features)
            f_all = f_rec[-(ctx + n_fut):]

        truth = None
        if rnn_truth is not None:
            rt = np.asarray(rnn_truth, dtype=np.float64)
            truth = torch.from_numpy(to_year_blocks(
                self.norm.transform_targets(rt[1 : 1 + C], t0=0))).float().to(dev)

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed)) if seed is not None else gen.seed()

        Y = torch.from_numpy(y_ctx).to(dev).unsqueeze(0).expand(M, -1, -1, -1).float()
        eid = None
        if esm_id is not None:
            eid = torch.full((1,), int(esm_id), dtype=torch.long, device=dev)
        e = None
        if cfg.model.esm_mode != "none":
            if esm_context is None:
                Yc, Fc = self._chunks(context_full, 1)
            else:
                Yc, Fc = self._chunks(esm_context, max_esm_chunks)
            z = None
            if esm_z is not None:
                z = torch.as_tensor(np.asarray(esm_z), dtype=torch.float32, device=dev)
                z = z.expand(M, -1) if z.dim() == 1 else z
            elif model.gaussian and esm_sample == "prior":
                z = model.sample_prior(M, generator=gen, device=dev)
            elif model.gaussian and esm_sample == "posterior":
                mu, lv = model.context_posterior(Yc[None], Fc[None])
                z = mu + (0.5 * lv).exp() * torch.randn(M, mu.shape[-1], device=dev,
                                                         generator=gen)
            elif esm_sample not in ("mean", "posterior", "prior"):
                raise ValueError(f"esm_sample={esm_sample!r}")
            if z is not None:
                e = model.esm_embedding(None, None, eid.expand(M) if eid is not None else None,
                                        z=z)
            else:
                e = model.esm_embedding(Yc[None], Fc[None], eid).expand(M, -1)
        if f_all is None:
            # history unknown: slow states start at the context, initialised by
            # the state estimator ("estimate") or naively ("naive")
            gw = torch.from_numpy(self.norm.transform_gmt(g_win)).float().to(dev)[None]
            init = None
            if slow_state == "estimate":
                if model.state_est is None:
                    print("[warn] this model has no state estimator; using slow_state='naive'")
                else:
                    init = model.estimate_state(Y[:1], gw[:, :ctx],
                                                e[:1] if e is not None else None)
            Fa = forcing_features_torch(gw, d.forcing_features, init,
                                        d.history_ramp_years).expand(M, -1, -1)
        else:
            Fa = torch.from_numpy(f_all).to(dev).unsqueeze(0).expand(M, -1, -1)
        Fe = model.embed_forcing(Fa)
        H, state = model.rnn.run(Y, Fe[:, :ctx], e)
        Hs = list(H.unbind(1))
        mu_ctx = model.forced_mean(H, Fe[:, :ctx], e)
        Ms = list(mu_ctx.float().unbind(1)) if mu_ctx is not None else [None] * ctx
        years = list(Y.unbind(1))                     # each (M, C, 12), full fields

        def prefix(k):
            yrs = years[k - ctx : k]
            if model.residual:
                yrs = [yy - mm for yy, mm in zip(yrs, Ms[k - ctx : k])]
            return torch.stack(yrs, 1)

        for j in range(n_fut):
            k = ctx + j
            y_prev = years[k - 1]
            if truth is not None and j > 0:
                y_prev = truth[j - 1].unsqueeze(0).expand(M, -1, -1)
            state, h = model.rnn.step(state, y_prev, Fe[:, k], e)
            Hs.append(h)
            mk = model.forced_mean(h, Fe[:, k], e)
            Ms.append(mk.float() if mk is not None else None)
            proj = None
            if area_weights is not None:
                proj = self._projector(area_weights, np.repeat(g_win[k - ctx : k + 1], 12))
                if model.residual:            # the projector acts on full fields
                    proj = self._residual_projector(proj, torch.stack(Ms[k - ctx : k + 1], 1))
            r = sample_year(model, self.diffusion, prefix(k),
                            torch.stack(Hs[k - ctx : k + 1], 1), e, n_steps=steps,
                            eta=eta, x0_clip=cfg.diffusion.x0_clip, generator=gen,
                            x0_projector=proj).float()
            years.append(r + Ms[k] if model.residual else r)
            if progress and (j % 10 == 9 or j == n_fut - 1):
                print(f"\r[sample] year {j + 1}/{n_fut}", end="", flush=True)
        if progress:
            print()

        lo = 0 if include_context else ctx
        def to_phys(seq):
            out = from_year_blocks(torch.stack(seq, 1).cpu().numpy())   # (M, C, 12 n)
            return np.stack([self.norm.inverse_transform_targets(o, t0=0) for o in out]
                            ).astype(np.float32)
        ens = to_phys(years[lo:])
        if not return_forced:
            return ens
        forced = to_phys(Ms[lo:]) if Ms[lo] is not None else None
        return ens, forced

    @staticmethod
    def _residual_projector(proj_full, M_win):
        """Wrap a full-field x0 projector for residual diffusion: add the
        forced means of the window, project, subtract them again."""
        from .model import years_to_window
        mw = years_to_window(M_win)                   # (M, C, W)

        def proj(x0):
            return proj_full(x0 + mw) - mw
        return proj

    @torch.no_grad()
    def state_check(self, sim: np.ndarray, start_year: int, esm_id: Optional[int] = None):
        """Diagnostic: the state estimator's slow state before the context
        that ends at ``start_year`` vs the truth from the full record.
        Returns (labels, estimate, truth) in physical GMT units."""
        d = self.cfg.data
        if self.model.state_est is None:
            raise ValueError("this model has no state estimator")
        sim = np.asarray(sim, dtype=np.float64)
        ctx = d.ctx_years
        s0 = start_year - ctx
        gn = self.norm.transform_gmt(sim[d.gmt_row, ::12])
        truth = _state_table(gn, d.forcing_features)[s0]
        c = sim[:, 12 * s0 : 12 * start_year]
        Y = torch.from_numpy(to_year_blocks(self.norm.transform_targets(
            c[1 : 1 + d.n_channels], t0=0))).float().to(self.device)[None]
        g = torch.from_numpy(gn[s0:start_year]).float().to(self.device)[None]
        e = None
        if self.cfg.model.esm_mode != "none":
            Yc, Fc = self._chunks(sim[:, : 12 * start_year], 1)
            eid = (torch.full((1,), int(esm_id), dtype=torch.long, device=self.device)
                   if esm_id is not None else None)
            e = self.model.esm_embedding(Yc[None], Fc[None], eid)
        est = self.model.estimate_state(Y, g, e)[0].cpu().numpy()
        taus, peak = state_layout(d.forcing_features)
        labels = [f"ema{t}" for t in taus] + (["peak"] if peak else [])
        to_phys = lambda v: np.asarray(v) * self.norm.gmt_sd + self.norm.gmt_mu  # noqa: E731
        return labels, to_phys(est), to_phys(truth)

    def emulate_sim(self, sim: np.ndarray, start_year: Optional[int] = None,
                    **kw) -> np.ndarray:
        """Emulate a whole simulation from its own GMT: the years before
        ``start_year`` (default: ``ctx_years``) are the real context -- the last
        ``ctx_years`` of them warm up the RNN, the last ``esm_ctx_years`` feed
        the ESM encoder unless ``esm_context=`` is given -- and everything from
        ``start_year`` on is generated.

        ``rnn_teacher_forcing=True`` lets the RNN read the simulation's real
        years (diagnostic, see ``sample(rnn_truth=...)``).

        Returns ``(n_members, n_tas + n_pr, T - 12 * start_year)``.
        """
        sim = np.asarray(sim)
        d = self.cfg.data
        start_year = d.ctx_years if start_year is None else int(start_year)
        if kw.get("slow_state", "history") != "history":
            # history unknown: hand over only the context years (and the
            # ESM-encoder years), nothing earlier
            n_keep = max(d.ctx_years, d.esm_ctx_years if kw.get("esm_context") is None
                         and self.cfg.model.esm_mode != "none" else 0)
            if start_year < n_keep:
                raise ValueError(f"start_year must be >= {n_keep}")
            gm = sim[d.gmt_row, ::12]
            if kw.pop("rnn_teacher_forcing", False):
                kw["rnn_truth"] = sim[:, 12 * start_year :]
            return self.sample(sim[:, 12 * (start_year - n_keep) : 12 * start_year],
                               gm[start_year:], **kw)
        need = d.ctx_years if kw.get("esm_context") is not None else max(
            d.ctx_years, d.esm_ctx_years if self.cfg.model.esm_mode != "none" else 0)
        if start_year < need:
            raise ValueError(f"start_year must be >= {need} (ctx_years / esm_ctx_years), "
                             f"or pass esm_context=")
        gm = sim[d.gmt_row, ::12]
        if kw.pop("rnn_teacher_forcing", False):
            kw["rnn_truth"] = sim[:, 12 * start_year :]
        return self.sample(sim[:, : 12 * start_year], gm[start_year:], **kw)

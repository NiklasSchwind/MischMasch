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
from .data import forcing_features, from_year_blocks, to_year_blocks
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
        ys, fs = [], []
        for c in range(k):
            a = arr[:, 12 * (n - (c + 1) * Le) : 12 * (n - c * Le)]
            ys.append(to_year_blocks(self.norm.transform_targets(a[1 : 1 + d.n_channels], t0=0)))
            fs.append(forcing_features(self.norm.transform_gmt(a[d.gmt_row, ::12]),
                                       d.forcing_features))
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
        steps: Optional[int] = None,
        eta: Optional[float] = None,
        seed: Optional[int] = None,
        area_weights: Optional[np.ndarray] = None,
        include_context: bool = False,
        progress: bool = True,
    ) -> np.ndarray:
        """Emulate the years after ``context``.

        context     : ``(1 + n_tas + n_pr, 12 * n)`` real simulation data in the
                      training layout (GMT row + tas + pr), column 0 = January
                      (``data.start_month``). Its last ``ctx_years`` years warm up
                      the RNN and are the first DiT prefix.
        gmt_future  : ANNUAL GMT (same units as row 0) for every year to emulate.
        esm_id      : required for esm_mode "onehot"/"both".
        esm_context : optional separate data for the ESM encoder, e.g. a whole
                      piControl run of the ESM (any length >= esm_ctx_years);
                      it is cut into esm_ctx_years chunks (at most
                      ``max_esm_chunks``, from the end) that the encoder pools
                      as one long sample. Default: the last esm_ctx_years of ``context``.

        Returns ``(n_members, n_tas + n_pr, 12 * n_future)`` in physical units
        (prepended by the ctx_years context years if ``include_context``).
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

        y_ctx = to_year_blocks(self.norm.transform_targets(context[1 : 1 + C], t0=0))
        g_all = np.concatenate([context[d.gmt_row, ::12], g_fut])
        f_all = forcing_features(self.norm.transform_gmt(g_all), d.forcing_features)

        Y = torch.from_numpy(y_ctx).to(dev).unsqueeze(0).expand(M, -1, -1, -1).float()
        Fa = torch.from_numpy(f_all).to(dev).unsqueeze(0).expand(M, -1, -1)
        eid = None
        if esm_id is not None:
            eid = torch.full((1,), int(esm_id), dtype=torch.long, device=dev)
        model = self.model
        e = None
        if cfg.model.esm_mode != "none":
            if esm_context is None:
                Yc, Fc = self._chunks(context_full, 1)
            else:
                Yc, Fc = self._chunks(esm_context, max_esm_chunks)
            e = model.esm_embedding(Yc[None], Fc[None], eid).expand(M, -1)
        Fe = model.embed_forcing(Fa)
        H, state = model.rnn.run(Y, Fe[:, :ctx], e)
        Hs = list(H.unbind(1))
        years = list(Y.unbind(1))                     # each (M, C, 12)

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed)) if seed is not None else gen.seed()

        for j in range(n_fut):
            k = ctx + j
            state, h = model.rnn.step(state, years[k - 1], Fe[:, k], e)
            Hs.append(h)
            proj = None
            if area_weights is not None:
                proj = self._projector(area_weights, np.repeat(g_all[k - ctx : k + 1], 12))
            yk = sample_year(model, self.diffusion, torch.stack(years[k - ctx : k], 1),
                             torch.stack(Hs[k - ctx : k + 1], 1), e, n_steps=steps,
                             eta=eta, x0_clip=cfg.diffusion.x0_clip, generator=gen,
                             x0_projector=proj)
            years.append(yk.float())
            if progress and (j % 10 == 9 or j == n_fut - 1):
                print(f"\r[sample] year {j + 1}/{n_fut}", end="", flush=True)
        if progress:
            print()

        out = torch.stack(years[0 if include_context else ctx :], 1).cpu().numpy()
        out = from_year_blocks(out)                   # (M, C, 12 * n)
        return np.stack([self.norm.inverse_transform_targets(o, t0=0) for o in out]
                        ).astype(np.float32)

    def emulate_sim(self, sim: np.ndarray, start_year: Optional[int] = None,
                    **kw) -> np.ndarray:
        """Emulate a whole simulation from its own GMT: the years before
        ``start_year`` (default: ``ctx_years``) are the real context -- the last
        ``ctx_years`` of them warm up the RNN, the last ``esm_ctx_years`` feed
        the ESM encoder unless ``esm_context=`` is given -- and everything from
        ``start_year`` on is generated.

        Returns ``(n_members, n_tas + n_pr, T - 12 * start_year)``.
        """
        sim = np.asarray(sim)
        d = self.cfg.data
        start_year = d.ctx_years if start_year is None else int(start_year)
        need = d.ctx_years if kw.get("esm_context") is not None else max(
            d.ctx_years, d.esm_ctx_years if self.cfg.model.esm_mode != "none" else 0)
        if start_year < need:
            raise ValueError(f"start_year must be >= {need} (ctx_years / esm_ctx_years), "
                             f"or pass esm_context=")
        gm = sim[d.gmt_row, ::12]
        return self.sample(sim[:, : 12 * start_year], gm[start_year:], **kw)

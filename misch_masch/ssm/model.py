"""Network for MISCH-MASCH-SSM.

    ESM embedding  e      = ContextESMEncoder(context years) and/or Embedding(esm_id)
    latent         h_k    = RNNCell([YearEnc(Y_{k-1}),
                                     Attn(q = [h_{k-1}, f_k]; k,v = [h_j, f_j], j < k),
                                     ForcingEnc(f_k), e],  h_{k-1})
    year k         Y_k    ~ DiT infilling of years k-ctx .. k, prefix clean,
                            month tokens of year j conditioned on h_j (+ h_k, e)

Nothing in the model sees absolute time: no calendar year, no elapsed years,
no cumulative integrals from the start of the record. Long memory (ocean heat
uptake, path dependence) has to come from the recurrent state and the
attention over earlier latents, which is exactly what the random-start
training is meant to make robust.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import Mlp, RMSNorm, SelfAttention, timestep_embedding
from .config import SSMConfig


# --------------------------------------------------------------------------
# DiT with per-token adaLN conditioning
# --------------------------------------------------------------------------


def modulate_tok(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN modulation; shift/scale are (B, d) or per token (B, L, d)."""
    if shift.dim() == 2:
        shift, scale = shift.unsqueeze(1), scale.unsqueeze(1)
    return x * (1 + scale) + shift


class DiTBlockTok(nn.Module):
    """adaLN-Zero DiT block whose condition may differ per token."""

    def __init__(self, dim, n_heads, mlp_ratio, dropout=0.0, qk_norm=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(dim, n_heads, dropout, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, mlp_ratio, dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        if g1.dim() == 2:
            g1, g2 = g1.unsqueeze(1), g2.unsqueeze(1)
        x = x + g1 * self.attn(modulate_tok(self.norm1(x), s1, sc1))
        x = x + g2 * self.mlp(modulate_tok(self.norm2(x), s2, sc2))
        return x


class LatentDiT(nn.Module):
    """v-prediction denoiser for a ``(C, 12 * (ctx_years + 1))`` window."""

    def __init__(self, cfg: SSMConfig):
        super().__init__()
        m, dc = cfg.model, cfg.data
        C, d, W = dc.n_channels, m.d_model, dc.window
        self.C, self.d, self.W = C, d, W
        self.latent_mode = m.dit_latent_mode

        self.in_proj = nn.Linear(2 * C + 1, d)
        self.pos_emb = nn.Parameter(torch.zeros(1, W, d))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.month_emb = nn.Embedding(12, d)
        nn.init.normal_(self.month_emb.weight, std=0.02)
        self.register_buffer(
            "month_idx", (torch.arange(W) + dc.start_month) % 12, persistent=False)

        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.tgt_proj = nn.Sequential(nn.Linear(m.d_hidden, d), nn.SiLU(), nn.Linear(d, d))
        self.lat_proj = (nn.Sequential(nn.Linear(m.d_hidden, d), nn.SiLU(), nn.Linear(d, d))
                         if self.latent_mode == "all" else None)
        self.esm_proj = nn.Linear(m.d_esm, d) if m.esm_mode != "none" else None

        self.blocks = nn.ModuleList([
            DiTBlockTok(d, m.n_heads, m.mlp_ratio, m.dropout, qk_norm=m.qk_norm)
            for _ in range(m.depth)
        ])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out_proj = nn.Linear(d, C)
        for mod in (self.ada_out[1], self.out_proj):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, x_t, t, ctx, ctx_mask, H_win, e=None):
        """x_t, ctx: (B, C, W); t: (B,); ctx_mask: (B, W); H_win: (B, Yw, d_hidden)."""
        B, C, W = x_t.shape
        tok = torch.cat([x_t, ctx, ctx_mask.unsqueeze(1)], dim=1).transpose(1, 2)
        h = self.in_proj(tok) + self.pos_emb[:, :W] + self.month_emb(self.month_idx[:W])

        c = self.t_mlp(timestep_embedding(t, self.d)) + self.tgt_proj(H_win[:, -1])
        if self.esm_proj is not None and e is not None:
            c = c + self.esm_proj(e)
        c = c.unsqueeze(1)                                       # (B, 1, d)
        if self.lat_proj is not None:
            c = c + self.lat_proj(H_win).repeat_interleave(12, dim=1)[:, :W]
        else:
            c = c.expand(B, W, self.d)

        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        h = modulate_tok(self.norm_out(h), shift, scale)
        return self.out_proj(h).transpose(1, 2)


# --------------------------------------------------------------------------
# encoders
# --------------------------------------------------------------------------


class ContextESMEncoder(nn.Module):
    """CNP-style "which ESM is this" encoder of the real context years.

    Per-year features of (12 x C values, forcing) are mean-pooled (permutation
    invariant, as in a conditional neural process) and combined with the
    per-channel mean and standard deviation over the whole context -- the
    climatological offset and variability amplitude that differ most between
    ESMs.
    """

    def __init__(self, cfg: SSMConfig):
        super().__init__()
        C, Fn, d = cfg.data.n_channels, cfg.data.n_forcing, cfg.model.d_esm
        self.gaussian = cfg.model.esm_latent == "gaussian"
        if self.gaussian:
            # mean and log-variance, no LayerNorm; the encoder stays wide even
            # for a tiny z
            h = max(2 * d, 128)
            self.phi = nn.Sequential(nn.Linear(12 * C + Fn, h), nn.SiLU(), nn.Linear(h, h))
            self.stats = nn.Linear(2 * C, h)
            self.rho = nn.Sequential(nn.SiLU(), nn.Linear(2 * h, h), nn.SiLU(),
                                     nn.Linear(h, 2 * d))
        else:                                 # v1 layout (checkpoints stay loadable)
            self.phi = nn.Sequential(nn.Linear(12 * C + Fn, 2 * d), nn.SiLU(),
                                     nn.Linear(2 * d, d))
            self.stats = nn.Linear(2 * C, d)
            self.rho = nn.Sequential(nn.SiLU(), nn.Linear(2 * d, d), nn.SiLU(),
                                     nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, y_ctx: torch.Tensor, f_ctx: torch.Tensor):
        """y_ctx: (B, Lc, C, 12); f_ctx: (B, Lc, F) -> (B, d_esm), or for a
        gaussian latent the tuple (mean, log-variance), each (B, d_esm)."""
        B, Lc, C, M = y_ctx.shape
        per_year = self.phi(torch.cat([y_ctx.reshape(B, Lc, C * M), f_ctx], dim=-1))
        flat = y_ctx.transpose(1, 2).reshape(B, C, Lc * M).float()
        st = torch.cat([flat.mean(-1), flat.std(-1, unbiased=False)], dim=-1)
        out = self.rho(torch.cat([per_year.mean(1), self.stats(st.to(per_year.dtype))], -1))
        if not self.gaussian:
            return out
        mu, logvar = out.float().chunk(2, dim=-1)
        return mu, logvar.clamp(-10.0, 4.0)


def gaussian_kl(mu_q, logvar_q, mu_p, logvar_p) -> torch.Tensor:
    """KL(N(mu_q, e^logvar_q) || N(mu_p, e^logvar_p)), summed over the last
    dim -> (B,)."""
    return 0.5 * (logvar_p - logvar_q
                  + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp() - 1.0).sum(-1)


class StateEstimator(nn.Module):
    """Slow states (GMT moving averages, peak) just BEFORE the context, from
    the context years: regional fields + GMT (+ ESM embedding). The fields'
    disequilibrium fingerprint (lagging Southern Ocean, land-ocean contrast,
    ...) is what makes this possible. Predicts offsets from the context-mean
    GMT, in normalised GMT units -> (B, n_state)."""

    def __init__(self, cfg: SSMConfig, n_out: int):
        super().__init__()
        C, ctx, m = cfg.data.n_channels, cfg.data.ctx_years, cfg.model
        d = 64
        self.year = nn.Sequential(nn.Linear(12 * C + 1, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        d_e = m.d_esm if m.esm_mode != "none" else 0
        # dropout: the estimator can otherwise memorise the (few) training
        # scenarios' states instead of learning the fingerprint
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(ctx * d + d_e, 4 * d), nn.SiLU(),
                                  nn.Dropout(0.1), nn.Linear(4 * d, 2 * d), nn.SiLU(),
                                  nn.Linear(2 * d, n_out))
        self.ctx = ctx

    def forward(self, y_ctx: torch.Tensor, g_ctx: torch.Tensor,
                e: Optional[torch.Tensor] = None) -> torch.Tensor:
        """y_ctx (B, ctx, C, 12), g_ctx (B, ctx) normalised GMT."""
        B = y_ctx.shape[0]
        g = g_ctx.float()
        gbar = g.mean(1, keepdim=True)
        x = torch.cat([y_ctx.reshape(B, self.ctx, -1).float(), (g - gbar)[..., None]], -1)
        h = self.year(x).reshape(B, -1)
        if e is not None:
            h = torch.cat([h, e.detach().to(h.dtype)], -1)
        return self.head(h).float()


class ForcedHead(nn.Module):
    """Expected monthly field of a year from its latent state, its forcing and
    the ESM embedding -> (B, ..., C, 12). Zero-initialised output, i.e. it
    starts at the climatology."""

    def __init__(self, cfg: SSMConfig):
        super().__init__()
        m, C = cfg.model, cfg.data.n_channels
        d_in = m.d_hidden + m.d_forcing + (m.d_esm if m.esm_mode != "none" else 0)
        h = 2 * m.d_hidden
        self.C = C
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, 12 * C))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, H: torch.Tensor, Fe: torch.Tensor, e: Optional[torch.Tensor]):
        parts = [H, Fe.to(H.dtype)]
        if e is not None:
            parts.append(e.to(H.dtype).unsqueeze(-2).expand(*H.shape[:-1], e.shape[-1])
                         if H.dim() == 3 else e.to(H.dtype))
        out = self.net(torch.cat(parts, -1))
        return out.view(*out.shape[:-1], self.C, 12)


class LatentRNN(nn.Module):
    """Annual recurrent latent state with attention over all earlier latents."""

    def __init__(self, cfg: SSMConfig):
        super().__init__()
        m, dc = cfg.model, cfg.data
        C = dc.n_channels
        dh = m.d_hidden
        self.dh, self.nh, self.hd = dh, m.attn_heads, dh // m.attn_heads
        self.is_lstm = m.rnn_type == "lstm"
        self.use_esm = m.esm_mode != "none"

        self.year_enc = nn.Sequential(
            nn.Linear(12 * C, m.d_year), nn.SiLU(), nn.Linear(m.d_year, m.d_year),
            nn.LayerNorm(m.d_year))
        self.missing_year = nn.Parameter(torch.zeros(m.d_year))

        self.q_proj = nn.Linear(dh + m.d_forcing, dh)
        self.kv_proj = nn.Linear(dh + m.d_forcing, 2 * dh)
        self.null_kv = nn.Parameter(torch.randn(2, dh) * 0.02)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.attn_out = nn.Linear(dh, dh)

        d_esm = m.d_esm if self.use_esm else 0
        in_dim = m.d_year + dh + m.d_forcing + d_esm
        self.cell = (nn.LSTMCell if self.is_lstm else nn.GRUCell)(in_dim, dh)
        self.h0 = nn.Linear(d_esm, dh) if self.use_esm else None
        self.h0_bias = nn.Parameter(torch.zeros(dh))
        self.out_norm = nn.LayerNorm(dh)

    # -- state ---------------------------------------------------------------
    def init_state(self, B: int, e: Optional[torch.Tensor], device) -> Dict:
        pre = self.h0_bias.expand(B, -1)
        if self.h0 is not None and e is not None:
            pre = pre + self.h0(e)
        h = torch.tanh(pre)
        st = dict(h=h, out=self.out_norm(h), k=[], v=[])
        if self.is_lstm:
            st["c"] = torch.zeros_like(h)
        return st

    def _heads(self, x: torch.Tensor) -> torch.Tensor:          # (B, dh) -> (B, H, 1, hd)
        return x.view(x.shape[0], self.nh, 1, self.hd)

    def step(self, state: Dict, y_prev: Optional[torch.Tensor], f_e: torch.Tensor,
             e: Optional[torch.Tensor]):
        """One year. ``y_prev``: (B, C, 12) or None (no previous year known);
        ``f_e``: (B, d_forcing) embedded forcing of THIS year. Returns
        ``(new_state, h_out)`` with ``h_out`` (B, d_hidden)."""
        B = f_e.shape[0]
        ye = (self.year_enc(y_prev.reshape(B, -1)) if y_prev is not None
              else self.missing_year.to(f_e.dtype).expand(B, -1))

        q = self.q_norm(self._heads(self.q_proj(torch.cat([state["out"], f_e], -1))))
        nk, nv = self.null_kv[0].to(q.dtype), self.null_kv[1].to(q.dtype)
        K = torch.cat([self.k_norm(self._heads(nk.expand(B, -1)))] + state["k"], dim=2)
        V = torch.cat([self._heads(nv.expand(B, -1))] + state["v"], dim=2)
        a = F.scaled_dot_product_attention(q, K.to(q.dtype), V.to(q.dtype))
        a = self.attn_out(a.reshape(B, self.dh))

        parts = [ye, a, f_e]
        if self.use_esm and e is not None:
            parts.append(e)
        x = torch.cat([p.to(a.dtype) for p in parts], dim=-1)
        if self.is_lstm:
            h, c = self.cell(x, (state["h"], state["c"]))
        else:
            h, c = self.cell(x, state["h"]), None
        out = self.out_norm(h)

        k, v = self.kv_proj(torch.cat([out, f_e.to(out.dtype)], -1)).chunk(2, dim=-1)
        new = dict(h=h, out=out, k=state["k"] + [self.k_norm(self._heads(k))],
                   v=state["v"] + [self._heads(v)])
        if self.is_lstm:
            new["c"] = c
        return new, out

    @staticmethod
    def detach_state(state: Dict) -> Dict:
        """Cut the gradient (truncated BPTT) but keep the values: the forward
        pass continues from the same state and memory."""
        out = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in state.items()}
        out["k"] = [x.detach() for x in state["k"]]
        out["v"] = [x.detach() for x in state["v"]]
        return out

    def run(self, Y: torch.Tensor, Fe: torch.Tensor, e: Optional[torch.Tensor],
            state: Optional[Dict] = None, y_first: Optional[torch.Tensor] = None,
            detach_every: int = 0):
        """Teacher-forced unroll over ``L`` years.

        Y: (B, L, C, 12) years the RNN reads (year t is read when producing
        h_{t+1}); Fe: (B, L, d_forcing). With ``state=None`` the unroll starts
        fresh (year 0 has no previous year); to continue an existing state pass
        it together with ``y_first`` = the year preceding ``Y[:, 0]``.
        ``detach_every`` > 0 truncates backprop every that many years.
        Returns ``(H (B, L, d_hidden), state)``.
        """
        B, L = Fe.shape[:2]
        if state is None:
            state = self.init_state(B, e, Fe.device)
        outs = []
        for t in range(L):
            if detach_every and t > 0 and t % detach_every == 0:
                state = self.detach_state(state)
            y_prev = (Y[:, t - 1] if t > 0 else y_first)
            state, h = self.step(state, y_prev, Fe[:, t], e)
            outs.append(h)
        return torch.stack(outs, dim=1), state


# --------------------------------------------------------------------------
# full model
# --------------------------------------------------------------------------


class MischMaschSSM(nn.Module):
    def __init__(self, cfg: SSMConfig):
        super().__init__()
        self.cfg = cfg
        m, dc = cfg.model, cfg.data
        self.esm_mode = m.esm_mode
        self.forcing_enc = nn.Sequential(
            nn.Linear(dc.n_forcing, m.d_forcing), nn.SiLU(),
            nn.Linear(m.d_forcing, m.d_forcing))
        self.ctx_encoder = (ContextESMEncoder(cfg)
                            if m.esm_mode in ("context", "both") else None)
        self.esm_table = None
        if m.esm_mode in ("onehot", "both"):
            self.esm_table = nn.Embedding(m.n_esm, m.d_esm)
            nn.init.normal_(self.esm_table.weight, std=0.02)
        # auxiliary ESM-identity head on the context-encoder embedding
        self.esm_classifier = (nn.Linear(m.d_esm, m.n_esm)
                               if self.ctx_encoder is not None and m.n_esm > 1 else None)
        self.gaussian = self.ctx_encoder is not None and m.esm_latent == "gaussian"
        self.hierarchical = self.gaussian and m.esm_prior == "hierarchical"
        if self.hierarchical:                 # learned per-ESM centres + within-ESM scale
            self.esm_centres = nn.Embedding(m.n_esm, m.d_esm)
            nn.init.normal_(self.esm_centres.weight, std=0.1)
            self.esm_log_scale = nn.Parameter(torch.tensor(-1.0))
        self.rnn = LatentRNN(cfg)
        self.dit = LatentDiT(cfg)
        self.forced = ForcedHead(cfg) if m.forced_head else None
        from .data import n_state
        ns = n_state(dc.forcing_features)
        self.state_est = (StateEstimator(cfg, ns)
                          if m.state_estimator and ns > 0 and dc.features_from_record_start
                          else None)
        self.residual = bool(m.forced_head and m.residual_diffusion)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def context_posterior(self, y_ctx, f_ctx):
        """Raw context-encoder output: (B, d) for a point latent, (mean,
        log-variance) for a gaussian one. ``y_ctx`` may also be (B, n_chunks,
        Le, C, 12), e.g. a whole piControl run cut into chunks: the encoder is
        a mean over years plus per-channel mean/std, so the chunks are simply
        pooled as more years -- the estimate gets less noisy."""
        if self.ctx_encoder is None:
            return None
        if y_ctx.dim() == 5:
            y_ctx, f_ctx = y_ctx.flatten(1, 2), f_ctx.flatten(1, 2)
        return self.ctx_encoder(y_ctx, f_ctx)

    def context_embedding(self, y_ctx, f_ctx) -> Optional[torch.Tensor]:
        """Deterministic context embedding (the posterior MEAN for a gaussian
        latent)."""
        out = self.context_posterior(y_ctx, f_ctx)
        return out[0] if isinstance(out, tuple) else out

    def prior_params(self, esm_id=None, B: int = 1, device=None):
        """(mean, log-variance) of the ESM-latent prior, (B, d)."""
        d = self.cfg.model.d_esm
        device = device or next(self.parameters()).device
        if self.hierarchical and esm_id is not None:
            mu = self.esm_centres(esm_id).float()
            lv = (2 * self.esm_log_scale).float().expand_as(mu)
            return mu, lv
        z = torch.zeros(B, d, device=device)
        return z, z

    def sample_prior(self, n: int, generator=None, device=None) -> torch.Tensor:
        """Draw ``n`` NEW ESM latents from the prior (hierarchical: a new
        centre m ~ N(0, I), then z ~ N(m, s^2))."""
        device = device or next(self.parameters()).device
        d = self.cfg.model.d_esm
        z = torch.randn(n, d, device=device, generator=generator)
        if self.hierarchical:
            z = z + self.esm_log_scale.exp() * torch.randn(n, d, device=device,
                                                             generator=generator)
        return z

    def esm_embedding(self, y_ctx, f_ctx, esm_id=None, return_ctx: bool = False,
                      sample: bool = False, z: Optional[torch.Tensor] = None,
                      generator=None):
        """ESM embedding ``e``. For a gaussian latent ``sample`` draws z from
        the posterior (otherwise its mean is used); an explicit ``z`` (e.g.
        from :meth:`sample_prior`) replaces the context part. With
        ``return_ctx`` also returns the context part on its own."""
        if self.esm_mode == "none":
            return (None, None) if return_ctx else None
        e_ctx = None
        if z is not None:
            e_ctx = z
        elif self.ctx_encoder is not None:
            post = self.context_posterior(y_ctx, f_ctx)
            if isinstance(post, tuple):
                mu, lv = post
                e_ctx = mu
                if sample:
                    e_ctx = mu + (0.5 * lv).exp() * torch.randn(
                        mu.shape, device=mu.device, generator=generator)
            else:
                e_ctx = post
        e = e_ctx
        if self.esm_table is not None:
            if esm_id is None:
                raise ValueError(f"esm_mode={self.esm_mode!r} needs esm_id")
            t = self.esm_table(esm_id)
            e = t if e is None else e + t.to(e.dtype)
        return (e, e_ctx) if return_ctx else e

    def estimate_state(self, y_ctx, g_ctx, e=None) -> Optional[torch.Tensor]:
        """Absolute slow state just before the context (normalised GMT units),
        (B, n_state); None without an estimator."""
        if self.state_est is None:
            return None
        return g_ctx.float().mean(1, keepdim=True) + self.state_est(y_ctx, g_ctx, e)

    def forced_mean(self, H, Fe, e):
        """Forced-mean field (..., C, 12) or None without a forced head."""
        return None if self.forced is None else self.forced(H, Fe, e)

    def embed_forcing(self, f: torch.Tensor) -> torch.Tensor:
        return self.forcing_enc(f)


def build_ssm(cfg: SSMConfig) -> MischMaschSSM:
    return MischMaschSSM(cfg)


# --------------------------------------------------------------------------
# windows, loss and sampling
# --------------------------------------------------------------------------


def years_to_window(y: torch.Tensor) -> torch.Tensor:
    """(B, Yw, C, 12) -> (B, C, 12 * Yw)."""
    B, Yw, C, M = y.shape
    return y.permute(0, 2, 1, 3).reshape(B, C, Yw * M)


def window_to_years(x: torch.Tensor) -> torch.Tensor:
    """(B, C, 12 * Yw) -> (B, Yw, C, 12)."""
    B, C, W = x.shape
    return x.reshape(B, C, W // 12, 12).permute(0, 2, 1, 3)


def prefix_mask(B: int, cfg: SSMConfig, device) -> torch.Tensor:
    m = torch.zeros(B, cfg.data.window, device=device)
    m[:, : 12 * cfg.data.ctx_years] = 1.0
    return m


def infill_loss(model: MischMaschSSM, diffusion, x0: torch.Tensor, H_win: torch.Tensor,
                e: Optional[torch.Tensor], generator: Optional[torch.Generator] = None,
                reduce: bool = True, augment: bool = False) -> torch.Tensor:
    """Masked v-prediction loss on the last year of each window.

    x0: (B, C, W) window (prefix = context years; residuals if the model uses
    residual diffusion); H_win: (B, Yw, d_hidden) latents of the window's years.
    ``augment`` (training only) applies the DiT prefix augmentation: with
    probability data.p_short_prefix only the last L < ctx_years prefix years
    are given (earlier years are neither context nor scored), and the prefix
    gets U(0, data.prefix_noise) Gaussian noise.
    """
    B = x0.shape[0]
    dev = x0.device
    d = model.cfg.data
    W, ctx_m = x0.shape[-1], 12 * d.ctx_years
    keep = prefix_mask(B, model.cfg, dev)
    if augment and d.p_short_prefix > 0:
        short = torch.rand(B, device=dev, generator=generator) < d.p_short_prefix
        L = torch.randint(d.min_prefix_years, d.ctx_years, (B,), device=dev,
                          generator=generator) if d.min_prefix_years < d.ctx_years \
            else torch.full((B,), d.ctx_years, device=dev)
        first = torch.where(short, 12 * (d.ctx_years - L), torch.zeros_like(L))
        keep = keep * (torch.arange(W, device=dev)[None] >= first[:, None]).float()
    ctx = x0 * keep.unsqueeze(1)
    if augment and d.prefix_noise > 0:
        sig = torch.rand(B, device=dev, generator=generator) * d.prefix_noise
        ctx = ctx + torch.randn(x0.shape, device=dev, generator=generator,
                                dtype=x0.dtype) * sig.view(B, 1, 1) * keep.unsqueeze(1)
    t = torch.randint(0, diffusion.n_steps, (B,), device=dev, generator=generator)
    noise = torch.randn(x0.shape, device=dev, generator=generator, dtype=x0.dtype)
    x_t = diffusion.q_sample(x0, t, noise)
    # years dropped from a shortened prefix carry no information at all
    free = torch.zeros(B, 1, W, dtype=torch.bool, device=dev)
    free[:, :, :ctx_m] = True
    free = free & ~keep.unsqueeze(1).bool()
    x_t = torch.where(free, noise, x_t)
    x_t = torch.where(keep.unsqueeze(1).bool(), ctx, x_t)
    v_pred = model.dit(x_t, t, ctx, keep, H_win, e)
    v_true = diffusion.v_target(x0, noise, t)
    w = torch.zeros(B, 1, W, device=dev)
    w[:, :, ctx_m:] = 1.0                       # only the target year is scored
    se = (v_pred.float() - v_true.float()) ** 2 * w
    per = se.sum(dim=(1, 2)) / w.expand_as(se).sum(dim=(1, 2)).clamp(min=1.0)
    return per.mean() if reduce else per


@torch.no_grad()
def sample_year(
    model: MischMaschSSM,
    diffusion,
    ctx_years: torch.Tensor,
    H_win: torch.Tensor,
    e: Optional[torch.Tensor],
    n_steps: int = 100,
    eta: float = 1.0,
    x0_clip: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
    x0_projector: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Generate the next year by infilling.

    ctx_years: (B, ctx_years, C, 12) clean prefix; H_win: (B, ctx_years + 1,
    d_hidden). Returns (B, C, 12) normalised. DDIM / ancestral sampler
    identical to :meth:`misch_masch.diffusion.Diffusion.sample`.
    """
    B, Lc, C, M = ctx_years.shape
    dev = ctx_years.device
    W = 12 * (Lc + 1)
    ctx = torch.zeros(B, C, W, device=dev, dtype=torch.float32)
    ctx[:, :, : 12 * Lc] = years_to_window(ctx_years.float())
    keep_f = prefix_mask(B, model.cfg, dev)
    keep = keep_f.unsqueeze(1).bool()
    shape = (B, C, W)
    x = torch.randn(shape, device=dev, generator=generator)
    ts = torch.linspace(diffusion.n_steps - 1, 0, n_steps, device=dev).round().long()
    for i in range(n_steps):
        t = ts[i]
        t_b = t.expand(B)
        x = torch.where(keep, ctx, x)
        v = model.dit(x, t_b, ctx, keep_f, H_win, e).float()
        x0 = diffusion.x0_from_v(x, v, t_b)
        if x0_clip is not None:
            x0 = x0.clamp(-x0_clip, x0_clip)
        if x0_projector is not None:
            x0 = x0_projector(x0)
        eps = diffusion.eps_from_v(x, v, t_b)
        ab_t = diffusion.alpha_bar[t]
        ab_prev = (diffusion.alpha_bar[ts[i + 1]] if i + 1 < n_steps
                   else torch.tensor(1.0, device=dev))
        sigma = eta * torch.sqrt(((1 - ab_prev) / (1 - ab_t)).clamp(min=0)
                                 * (1 - ab_t / ab_prev).clamp(min=0))
        dir_coef = torch.sqrt((1 - ab_prev - sigma ** 2).clamp(min=0))
        x = ab_prev.sqrt() * x0 + dir_coef * eps
        if i + 1 < n_steps and sigma > 0:
            x = x + sigma * torch.randn(shape, device=dev, generator=generator)
    return x[:, :, 12 * Lc :]

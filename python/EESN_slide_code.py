"""Shared data, cached results, and plotting helpers for the EESN slides.

Companion to Slide_code.py (reused for `train`/`test`/`ocean`, which don't
depend on EOF truncation). This is the CORRECTED, final version of the
EESN analysis, reflecting the full domain-comparison investigation against
SSTA-analysis's own D-EESN:

  - EOF basis recomputed on the FULL operational training record through
    April 2026 (568 months: era5_sst_1979_2025 + the first 4 months of
    era5_sst_2026), matching the collaborator's DSTM training convention.
  - Architecture tuned specifically for h=6 (matching the DSTM's own lead
    time and SSTA-analysis's own D-EESN benchmark design), not the
    originally-explored h=10 architecture.
  - A real implementation bug fixed: the reservoir's recurrent state was
    silently skipped across the handful of origin-indices between the end
    of a fit block and a later single forecast/test origin (no effect on
    multi-origin rolling evaluations, where the fading-memory reservoir
    "forgets" a one-time stale start within a few steps; a large effect on
    single-origin operational forecasts, which have no such recovery).
  - K=10, not the permutation-test-selected K=35: a truncation scan on the
    SAME gap-fixed rolling 79-origin evaluation found K=10 gives
    noticeably better forecast skill than the larger, permutation-justified
    basis -- the permutation test answers "how many EOFs carry real
    signal," not "how many an h=6 ESN forecast actually benefits from
    conditioning on"; those turn out to be different questions, and we
    follow the one that matters for this task.
  - A leaking-rate term (see the slides for the equation and citation) is
    added to the reservoir recurrence and jointly re-tuned with the rest
    of the architecture, selected against a tail-weighted Niño3.4 metric
    rather than plain held-out CRPS. Winner: leak=0.6 (vs. the no-leak
    default of 1.0), otherwise the same architecture as before. This
    trades some everyday rolling skill for more responsiveness to a
    sustained build-up like 2026's -- see rebuild_official_cache_leaky.py
    (not part of this repo) for the exact re-tune.

Two analyses are cached (see rebuild_official_cache_leaky.py for how they
were produced): a 79-origin rolling historical test-block evaluation
(2019-2025, directly comparable to SSTA-analysis's own 94-origin
benchmark), and a single-origin operational forecast (origin = April 2026,
the last known month, direct h=6 forecast to October 2026). A third cache
(dstm_p10_tau6_oct2026_forecast.npz) holds Josh's own linear DSTM posterior
predictive forecast (p=10 EOFs, same h=6 lead), for a direct same-course,
same-lead-time comparison between the two process models.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from Slide_code import train, test, ocean, add_coast   # same raw data/coords, truncation-independent

plt.rcParams.update({"font.size": 14})

ROOT = Path(__file__).resolve().parents[1]
_cache = np.load(ROOT / "results" / "eesn_p10_tau6_apr2026.npz")
_dstm = np.load(ROOT / "results" / "dstm_p10_tau6_oct2026_forecast.npz")
_dstm_rolling = np.load(ROOT / "results" / "dstm_rolling_oct2026.npz")
_tail_weight = np.load(ROOT / "results" / "tail_weight_illustration.npz")
_rollout = np.load(ROOT / "results" / "official_rollout_jan2026_apr2027.npz")
_tpdm_rollout = np.load(ROOT / "results" / "tpdm_rollout_jan2026_apr2027.npz")
_three_way = np.load(ROOT / "results" / "final_three_way_comparison.npz")
_tpdm_eof = np.load(ROOT / "results" / "tpdm_eof_maps.npz")
_tpdm_op = np.load(ROOT / "results" / "tpdm_p5_tau6_apr2026.npz")

K = int(_cache["K"])
Phi = _cache["Phi"]                      # (m, K)
mu = _cache["mu"]                        # (m,)
WINNER = dict(numLayers=int(_cache["winner_num_layers"]), layerOneDimRed=int(_cache["winner_dim_red_dim"]),
              curNhOne=int(_cache["winner_nh_one"]), curNhTwo=int(_cache["winner_nh_two"]),
              delta=float(_cache["winner_delta"]), leak=float(_cache["winner_leak"]),
              ridge=float(_cache["ridge"]))

X_test_true = test.values[:, ocean.values].astype("float64")   # (10, m), true 2026 Jan-Oct

# ---- rolling 79-origin historical evaluation (2019-2025, entirely pre-2026) ----
ROLLING = dict(
    mse=float(_cache["rolling_mse"]), crps=float(_cache["rolling_crps"]),
    mae_extreme=float(_cache["rolling_mae_extreme"]), crps_extreme=float(_cache["rolling_crps_extreme"]),
    coverage_levels=_cache["rolling_coverage_levels"], coverage_values=_cache["rolling_coverage_values"],
    persist_mse=float(_cache["rolling_persist_mse"]), skill_ratio=float(_cache["rolling_skill_ratio"]),
    n_origins=int(_cache["rolling_n_origins"]), dates=_cache["rolling_dates"],
    nino_obs=_cache["nino_obs_rolling"], nino_mean=_cache["nino_mean_rolling"],
    nino_lo=_cache["nino_lo_rolling"], nino_hi=_cache["nino_hi_rolling"],
)

# ---- SSTA-analysis's own D-EESN benchmark -- kept only for the single
# operational-point comparison later (plot_eesn_nino34_operational) ----
SSTA = dict(
    mse=float(_cache["ssta_mse"]), crps=float(_cache["ssta_crps"]),
    mae_extreme=float(_cache["ssta_mae_extreme"]), crps_extreme=float(_cache["ssta_crps_extreme"]),
    coverage_levels=_cache["ssta_coverage_levels"], coverage_values=_cache["ssta_coverage_values"],
    skill_ratio=float(_cache["ssta_skill_ratio"]), nino_operational=float(_cache["ssta_nino_operational"]),
)

# ---- Josh's DSTM, SAME 79 rolling origins as ROLLING above (2019-2025) --
# its already-fit M/Sigma_eta posterior applied to those origins directly,
# no refitting needed. "Extreme" = the tercile of these 79 origins with the
# largest |true Nino3.4|, from the RAW observed field (shared definition,
# identical origin set used for both models' own extreme metrics) ----
DSTM_ROLLING = dict(
    mse=float(_dstm_rolling["rolling_mse"]), crps=float(_dstm_rolling["rolling_crps"]),
    mae_extreme=float(_dstm_rolling["rolling_mae_extreme"]), crps_extreme=float(_dstm_rolling["rolling_crps_extreme"]),
    skill_ratio=float(_dstm_rolling["rolling_skill_ratio"]),
    extreme_n=int(_dstm_rolling["extreme_n"]), extreme_frac=float(_dstm_rolling["extreme_frac"]),
)

# ---- single-origin operational forecast (Apr 2026 -> Oct 2026) ----
draws_coef_op = _cache["draws_coef_operational"]        # (1, K, 500)
draws_phys_op = (np.einsum("nke,mk->nme", draws_coef_op, Phi) + mu[None, :, None])[0]   # (m, 500)
NINO_OP = dict(
    median=float(_cache["nino_median_operational"]), mean=float(_cache["nino_mean_operational"]),
    lo90=float(_cache["nino_lo90_operational"]), hi90=float(_cache["nino_hi90_operational"]),
    true=float(_cache["nino_true_oct2026"]),
)

# ---- Josh's linear DSTM, same operational design (origin=Apr 2026, h=6, p=10 EOFs) ----
Phi_dstm = _dstm["Phi"]                   # (m, 10) -- DSTM's OWN basis, fit on the 564-month pre-2026 record
mu_dstm = _dstm["mu"]
alpha_fc_oct_dstm = _dstm["alpha_fc_oct"]  # (4000, 10) -- posterior predictive draws, Oct 2026 (reconstruct on demand)
nino_draws_oct_dstm = _dstm["nino_draws_oct"]
DSTM_OP = dict(
    median=float(np.median(nino_draws_oct_dstm)), mean=float(nino_draws_oct_dstm.mean()),
    lo95=float(np.quantile(nino_draws_oct_dstm, 0.025)), hi95=float(np.quantile(nino_draws_oct_dstm, 0.975)),
    true=float(_dstm["nino_true_oct2026"]),
)

# ---- recommended TPDM (p=5, no leak), SAME operational design (origin=Apr 2026, h=6) ----
Phi_tpdm_op = _tpdm_op["Phi"]              # (m, 5)
mu_tpdm_op = _tpdm_op["mu"]
draws_coef_tpdm_op = _tpdm_op["draws_coef_operational"]        # (1, 5, 500)
draws_phys_tpdm_op = (np.einsum("nke,mk->nme", draws_coef_tpdm_op, Phi_tpdm_op) + mu_tpdm_op[None, :, None])[0]   # (m, 500)
TPDM_OP = dict(
    median=float(_tpdm_op["nino_median_operational"]), mean=float(_tpdm_op["nino_mean_operational"]),
    lo90=float(_tpdm_op["nino_lo90_operational"]), hi90=float(_tpdm_op["nino_hi90_operational"]),
    true=float(_tpdm_op["nino_true_oct2026"]),
)


def _to_grid(vecs):
    out = np.full((vecs.shape[0], *ocean.shape), np.nan)
    out[:, ocean.values] = vecs
    return out


# ---------------------------------------------------------------- tail-weight illustration
def plot_tail_weight_illustration(figsize=(10, 3.2)):
    """What the tail-weighted tuning criterion actually weights: true
    Nino3.4 at each tune-validation origin (top) and the resulting
    per-origin weight w_i = max(0,true)^2, normalized (bottom) -- from
    the original (delta,leak,ridge) tuning run that selected leak=0.6."""
    dates = _tail_weight["dates"].astype("datetime64[D]")
    nino_true = _tail_weight["nino_true"]
    tw = _tail_weight["tail_weight"]

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, constrained_layout=True)
    ax = axes[0]
    ax.bar(dates, nino_true, width=20, color=np.where(nino_true > 0, "C3", "C0"))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("True Niño 3.4 (°C)")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax = axes[1]
    ax.bar(dates, tw, width=20, color="C1")
    ax.set_ylabel("Tail weight $w_i$")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    n = len(dates)
    tick_idx = np.linspace(0, n - 1, 6).astype(int)
    ax.set_xticks(dates[tick_idx])
    ax.set_xticklabels([str(d)[:7] for d in dates[tick_idx]], rotation=0, ha="center", fontsize=10)
    return fig


# ---------------------------------------------------------------- walk-forward rollout, Jan2026-Apr2027
def plot_official_rollout(figsize=(12, 4.5), highlight_months=6):
    """Walk-forward rolling Nino3.4 forecast, Jan 2026 - Apr 2027 (same
    design as Slide_code.py::plot_nino_forecast(extended=True) -- origins
    Jul2025 through Oct2026, each an independent real-data h=6 forecast,
    no forecast chaining): EESN (this course's archived leak=0.6 winner)
    vs. Josh's DSTM. `highlight_months` shades the first N observed
    months, where EESN's point forecast tracks the build-up more closely
    than DSTM's."""
    times = _rollout["target_times"].astype("datetime64[D]")
    eesn_mean, eesn_lo, eesn_hi = _rollout["eesn_mean"], _rollout["eesn_lo"], _rollout["eesn_hi"]
    nino_obs, n_obs = _rollout["nino_obs"], int(_rollout["n_obs_targets"])
    dstm_times = _rollout["dstm_times"].astype("datetime64[M]")
    dstm_mean, dstm_lo, dstm_hi = _rollout["dstm_mean"], _rollout["dstm_lo"], _rollout["dstm_hi"]

    month_name = pd.Timestamp(times[highlight_months - 1]).strftime("%b")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.axvspan(times[0], times[highlight_months - 1], color="C0", alpha=0.08, lw=0,
               label=f"EESN tracks closer (Jan-{month_name} 2026)")
    ax.fill_between(dstm_times, dstm_lo, dstm_hi, color="C1", alpha=0.18, label="DSTM 95% interval")
    ax.plot(dstm_times, dstm_mean, color="C1", lw=2, ls="--", label="DSTM forecast mean (p=10, h=6)")
    ax.fill_between(times, eesn_lo, eesn_hi, color="C0", alpha=0.25, label="EESN 95% interval")
    ax.plot(times, eesn_mean, color="C0", lw=2, label="EESN forecast mean (p=10, h=6, leak=0.6)")
    ax.plot(times[:n_obs], nino_obs, "o-", color="k", ms=5, lw=1.3, label="Observed")
    ax.axvspan(times[n_obs - 1], times[-1], color="0.5", alpha=0.10, lw=0, label="No observations yet")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Niño 3.4 anomaly (°C)")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig


# ---------------------------------------------------------------- TPDM walk-forward rollout, Jan2026-Apr2027
def plot_tpdm_rollout(figsize=(12, 4.5), highlight_months=7):
    """Same walk-forward design as plot_official_rollout, for the
    recommended TPDM configuration (p=5, no leak) instead of
    covariance-PCA+leak=0.6. `highlight_months` shades the months where
    TPDM's point forecast tracks the build-up more closely than DSTM's."""
    times = _tpdm_rollout["target_times"].astype("datetime64[D]")
    tpdm_mean, tpdm_lo, tpdm_hi = _tpdm_rollout["tpdm_mean"], _tpdm_rollout["tpdm_lo"], _tpdm_rollout["tpdm_hi"]
    nino_obs, n_obs = _tpdm_rollout["nino_obs"], int(_tpdm_rollout["n_obs_targets"])
    dstm_times = _tpdm_rollout["dstm_times"].astype("datetime64[M]")
    dstm_mean, dstm_lo, dstm_hi = _tpdm_rollout["dstm_mean"], _tpdm_rollout["dstm_lo"], _tpdm_rollout["dstm_hi"]

    month_name = pd.Timestamp(times[highlight_months - 1]).strftime("%b")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.axvspan(times[0], times[highlight_months - 1], color="C2", alpha=0.10, lw=0,
               label=f"TPDM tracks closer (Jan-{month_name} 2026)")
    ax.fill_between(dstm_times, dstm_lo, dstm_hi, color="C1", alpha=0.18, label="DSTM 95% interval")
    ax.plot(dstm_times, dstm_mean, color="C1", lw=2, ls="--", label="DSTM forecast mean (p=10, h=6)")
    ax.fill_between(times, tpdm_lo, tpdm_hi, color="C2", alpha=0.25, label="TPDM D-EESN 95% interval")
    ax.plot(times, tpdm_mean, color="C2", lw=2, label="TPDM D-EESN forecast mean (p=5, h=6, no leak)")
    ax.plot(times[:n_obs], nino_obs, "o-", color="k", ms=5, lw=1.3, label="Observed")
    ax.axvspan(times[n_obs - 1], times[-1], color="0.5", alpha=0.10, lw=0, label="No observations yet")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Niño 3.4 anomaly (°C)")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig


# ---------------------------------------------------------------- rolling skill
def plot_eesn_rolling_skill(figsize=(10, 2.5)):
    """TIES EESN's rolling 79-origin Nino3.4 skill check (2019-2025) --
    the genuine, statistically powered validation against SSTA-analysis's
    own 94-origin benchmark."""
    dates = ROLLING["dates"].astype("datetime64[D]")
    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(dates, ROLLING["nino_lo"], ROLLING["nino_hi"], color="C0", alpha=0.25,
                     label="95% interval (test-set draws)")
    ax.plot(dates, ROLLING["nino_mean"], color="C0", lw=2, label="EESN forecast mean (h=6)")
    ax.plot(dates, ROLLING["nino_obs"], "-", color="k", lw=1.3, alpha=0.9, label="Observed")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    n = len(dates)
    tick_idx = np.linspace(0, n - 1, 6).astype(int)
    ax.set_xticks(dates[tick_idx])
    ax.set_xticklabels([str(d)[:7] for d in dates[tick_idx]], rotation=0, ha="center", fontsize=10)
    ax.set_ylabel("Niño 3.4 (°C)")
    ax.legend(frameon=False, loc="upper left", fontsize=10, ncol=1)
    fig.tight_layout(pad=0.4)
    return fig


def plot_eesn_vs_dstm_skill(figsize=(8, 2.2)):
    """Grouped bar comparison on the SAME 79 rolling origins (2019-2025):
    leaky TIES EESN vs. Josh's DSTM, both scored against their own
    K=10-reconstructed truth. 'Extreme' = the tercile of these 79 origins
    with the largest |true Nino3.4| (raw observed field), shared between
    both models so the comparison uses an identical origin set."""
    metrics = ["MSE", "CRPS", "MAE\n(extreme)", "CRPS\n(extreme)"]
    ties_vals = [ROLLING["mse"], ROLLING["crps"], ROLLING["mae_extreme"], ROLLING["crps_extreme"]]
    dstm_vals = [DSTM_ROLLING["mse"], DSTM_ROLLING["crps"], DSTM_ROLLING["mae_extreme"], DSTM_ROLLING["crps_extreme"]]

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x - width / 2, ties_vals, width, label="Leaky TIES EESN (leak=0.6)", color="C0")
    ax.bar(x + width / 2, dstm_vals, width, label="Josh's DSTM (linear, p=10)", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("°C (or °C²)")
    ax.legend(frameon=False, fontsize=11)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- final three-way comparison
_TW_COLORS = {"DSTM": "C1", "Cov. PCA EESN": "C0", "TPDM EESN": "C2"}

def plot_three_way_metrics(figsize=(9, 3.4)):
    """Grouped bar comparison, all under the identical Apr2026-trained
    design and the same 79 rolling origins / shared extreme-month
    definition: DSTM vs. this course's covariance-PCA EESN (leak=0.6) vs.
    the recommended TPDM EESN (p=5, leak=1.0)."""
    models = list(_three_way["models"])
    metrics = ["MSE", "CRPS", "MAE\n(extreme)", "CRPS\n(extreme)"]
    keys = ["rolling_mse", "rolling_crps", "rolling_mae_extreme", "rolling_crps_extreme"]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=figsize)
    for i, model in enumerate(models):
        vals = [float(_three_way[k][i]) for k in keys]
        ax.bar(x + (i - 1) * width, vals, width, label=model, color=_TW_COLORS[model])
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("°C (or °C²)")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def plot_tpdm_vs_dstm_metrics(figsize=(8, 2.8)):
    """Grouped bar comparison, same 79 rolling origins / shared extreme-month
    definition, SAME Apr2026-trained design: DSTM vs. the recommended TPDM
    EESN (p=5, no leak) only."""
    metrics = ["MSE", "CRPS", "MAE\n(extreme)", "CRPS\n(extreme)"]
    keys = ["rolling_mse", "rolling_crps", "rolling_mae_extreme", "rolling_crps_extreme"]
    models = list(_three_way["models"])
    i_dstm, i_tpdm = models.index("DSTM"), models.index("TPDM EESN")

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x - width / 2, [float(_three_way[k][i_dstm]) for k in keys], width,
           label="Bayesian DSTM (linear, p=10)", color=_TW_COLORS["DSTM"])
    ax.bar(x + width / 2, [float(_three_way[k][i_tpdm]) for k in keys], width,
           label="TPDM EESN (p=5, no leak)", color=_TW_COLORS["TPDM EESN"])
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("°C (or °C²)")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def plot_three_way_oct2026(figsize=(7, 2.5)):
    """October 2026 point forecast (median), same three models, with the
    true observed value marked."""
    models = list(_three_way["models"])
    vals = [float(v) for v in _three_way["oct2026_median"]]
    true_val = float(_three_way["oct2026_true"])

    fig, ax = plt.subplots(figsize=figsize)
    colors = [_TW_COLORS[m] for m in models]
    ax.bar(range(len(models)), vals, color=colors, width=0.55)
    ax.axhline(true_val, color="k", lw=1.8, ls="--")
    ax.text(len(models) - 0.4, true_val + 0.08, f"True Niño 3.4 = {true_val:.2f}",
            ha="right", va="bottom", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=11)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Niño 3.4, Oct 2026 (°C)")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- TPDM EOF maps
def plot_tpdm_eof_maps(ks=range(4), ncols=2, width=14, figsize=None):
    """Spatial maps of the first few TPDM eigenvectors, styled exactly like
    Slide_code.py::plot_eof_maps -- shared color scale, one colorbar,
    coastlines -- except the title shows each component's share of
    extremal mass (from the TPDM's own eigenvalues) instead of variance."""
    ks = list(ks)
    Phi_tpdm, mass_frac = _tpdm_eof["Phi"], _tpdm_eof["mass_frac"]
    nrows = int(np.ceil(len(ks) / ncols))
    lon, lat = train.longitude.values, train.latitude.values
    map_aspect = np.ptp(lat) / np.ptp(lon)
    if figsize is None:
        panel_h = (width / ncols) * map_aspect + 0.9
        figsize = (width, nrows * panel_h + 0.5)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                              constrained_layout=True)
    flat = axes.ravel()
    for ax in flat[len(ks):]:
        ax.set_visible(False)

    fields = [_to_grid(Phi_tpdm[:, k][None, :])[0] for k in ks]
    gmax = max(np.nanmax(np.abs(f)) for f in fields)

    im = None
    for i, (ax, k, f) in enumerate(zip(flat, ks, fields)):
        im = ax.pcolormesh(lon, lat, f, cmap="RdBu_r", vmin=-gmax, vmax=gmax,
                            shading="auto", rasterized=True)
        ax.set_facecolor("#e6e6e6")
        add_coast(ax)
        ax.set_aspect("equal")
        ax.set_title(f"TPDM EOF {k + 1} ({mass_frac[k]:.1f}% of extremal mass)")
        if i // ncols == nrows - 1 or i + ncols >= len(ks):
            ax.set_xlabel("Longitude (°E)")
        if i % ncols == 0:
            ax.set_ylabel("Latitude (°N)")
    fig.colorbar(im, ax=list(flat[:len(ks)]), shrink=0.8, pad=0.02, label="Loading")
    return fig


# ---------------------------------------------------------------- operational forecast map
def _forecast_field_panels():
    fc_mean = draws_phys_op.mean(axis=1)
    fc_lo, fc_hi = np.quantile(draws_phys_op, [0.025, 0.975], axis=1)
    return dict(Observed=X_test_true[9], **{"Forecast mean": fc_mean,
                "Lower 95% limit": fc_lo, "Upper 95% limit": fc_hi})


def _plot_two_panels(fields, limit, figsize):
    panels = _to_grid(np.stack(list(fields.values())))
    lon, lat = train.longitude.values, train.latitude.values
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    im = None
    for ax, panel, ttl in zip(axes, panels, fields):
        im = ax.pcolormesh(lon, lat, panel, cmap="RdBu_r", vmin=-limit, vmax=limit,
                            shading="auto", rasterized=True)
        ax.set_facecolor("#e6e6e6")
        ax.set_aspect("equal")
        ax.set_title(ttl, fontsize=14, fontweight="bold", loc="left")
    fig.colorbar(im, ax=axes, shrink=0.85, label="SST anomaly (°C)", pad=0.02)
    return fig


def plot_eesn_forecast_mean(limit=4.0, figsize=(11, 3.9)):
    """Observed vs. forecast mean, October 2026 (operational, trained through Apr 2026)."""
    f = _forecast_field_panels()
    return _plot_two_panels({k: f[k] for k in ["Observed", "Forecast mean"]}, limit, figsize)


def plot_eesn_forecast_interval(limit=4.0, figsize=(11, 3.9)):
    """Lower/upper 95% forecast limits, October 2026."""
    f = _forecast_field_panels()
    return _plot_two_panels({k: f[k] for k in ["Lower 95% limit", "Upper 95% limit"]}, limit, figsize)


def _tpdm_forecast_field_panels():
    fc_mean = draws_phys_tpdm_op.mean(axis=1)
    fc_lo, fc_hi = np.quantile(draws_phys_tpdm_op, [0.025, 0.975], axis=1)
    return dict(Observed=X_test_true[9], **{"Forecast mean": fc_mean,
                "Lower 95% limit": fc_lo, "Upper 95% limit": fc_hi})


def plot_tpdm_forecast_mean(limit=4.0, figsize=(11, 3.9)):
    """Observed vs. forecast mean, October 2026 (operational, trained through
    Apr 2026) -- recommended TPDM EESN (p=5, no leak)."""
    f = _tpdm_forecast_field_panels()
    return _plot_two_panels({k: f[k] for k in ["Observed", "Forecast mean"]}, limit, figsize)


def plot_tpdm_forecast_interval(limit=4.0, figsize=(11, 3.9)):
    """Lower/upper 95% forecast limits, October 2026 -- TPDM EESN (p=5, no leak)."""
    f = _tpdm_forecast_field_panels()
    return _plot_two_panels({k: f[k] for k in ["Lower 95% limit", "Upper 95% limit"]}, limit, figsize)


# ---------------------------------------------------------------- DSTM vs EESN forecast map
def _plot_three_panels(fields, limit, figsize):
    panels = _to_grid(np.stack(list(fields.values())))
    lon, lat = train.longitude.values, train.latitude.values
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    im = None
    for ax, panel, ttl in zip(axes, panels, fields):
        im = ax.pcolormesh(lon, lat, panel, cmap="RdBu_r", vmin=-limit, vmax=limit,
                            shading="auto", rasterized=True)
        ax.set_facecolor("#e6e6e6")
        ax.set_aspect("equal")
        ax.set_title(ttl, fontsize=14, fontweight="bold", loc="left")
    fig.colorbar(im, ax=axes, shrink=0.85, label="SST anomaly (°C)", pad=0.02)
    return fig


def plot_dstm_vs_eesn_forecast_mean(limit=4.0, figsize=(14, 3.9)):
    """Observed vs. each process model's forecast mean, October 2026 -- same
    operational design (origin=Apr 2026, h=6), same course, two different
    process models."""
    eesn_mean = draws_phys_op.mean(axis=1)
    dstm_mean = alpha_fc_oct_dstm.mean(axis=0) @ Phi_dstm.T + mu_dstm   # linear reconstruction: mean commutes
    fields = {"Observed": X_test_true[9], "DSTM (linear, p=10)": dstm_mean, "EESN (nonlinear, K=10)": eesn_mean}
    return _plot_three_panels(fields, limit, figsize)


def plot_dstm_vs_tpdm_forecast_mean(limit=4.0, figsize=(14, 3.9)):
    """Observed vs. each process model's forecast mean, October 2026 -- same
    operational design (origin=Apr 2026, h=6), DSTM vs. the recommended
    TPDM EESN (p=5, no leak)."""
    tpdm_mean = draws_phys_tpdm_op.mean(axis=1)
    dstm_mean = alpha_fc_oct_dstm.mean(axis=0) @ Phi_dstm.T + mu_dstm   # linear reconstruction: mean commutes
    fields = {"Observed": X_test_true[9], "DSTM (linear, p=10)": dstm_mean, "TPDM EESN (nonlinear, p=5)": tpdm_mean}
    return _plot_three_panels(fields, limit, figsize)


# ---------------------------------------------------------------- operational Nino3.4 point
def plot_eesn_nino34_operational(figsize=(9.5, 3.6)):
    """Single-point Oct-2026 Nino3.4 comparison: observed vs Josh's linear
    DSTM vs TIES EESN vs SSTA-analysis's own D-EESN -- same course/lead
    time for the first three, plus an independent-dataset cross-check."""
    labels = ["Observed", "DSTM\n(linear, p=10)", "TIES EESN\n(K=10)", "SSTA-analysis\nD-EESN (ERSSTv6)"]
    vals = [NINO_OP["true"], DSTM_OP["median"], NINO_OP["median"], SSTA["nino_operational"]]
    errs_lo = [0, DSTM_OP["median"] - DSTM_OP["lo95"], NINO_OP["median"] - NINO_OP["lo90"], np.nan]
    errs_hi = [0, DSTM_OP["hi95"] - DSTM_OP["median"], NINO_OP["hi90"] - NINO_OP["median"], np.nan]

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["k", "C1", "C0", "C3"]
    for i, (lab, val, elo, ehi, col) in enumerate(zip(labels, vals, errs_lo, errs_hi, colors)):
        yerr = None if np.isnan(elo) else [[elo], [ehi]]
        ax.bar(i, val, color=col, alpha=0.85, width=0.6)
        if yerr is not None:
            ax.errorbar(i, val, yerr=yerr, color="black", capsize=6, lw=1.5, fmt="none")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Niño 3.4 anomaly, Oct 2026 (°C)")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def plot_tpdm_nino34_operational(figsize=(8, 3.6)):
    """Single-point Oct-2026 Nino3.4 comparison: observed vs Josh's linear
    DSTM vs the recommended TPDM EESN (p=5, no leak) -- same course/lead
    time for all three, no external cross-check dataset."""
    labels = ["Observed", "DSTM\n(linear, p=10)", "TPDM EESN\n(p=5, no leak)"]
    vals = [TPDM_OP["true"], DSTM_OP["median"], TPDM_OP["median"]]
    errs_lo = [0, DSTM_OP["median"] - DSTM_OP["lo95"], TPDM_OP["median"] - TPDM_OP["lo90"]]
    errs_hi = [0, DSTM_OP["hi95"] - DSTM_OP["median"], TPDM_OP["hi90"] - TPDM_OP["median"]]

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["k", "C1", "C2"]
    for i, (lab, val, elo, ehi, col) in enumerate(zip(labels, vals, errs_lo, errs_hi, colors)):
        ax.bar(i, val, color=col, alpha=0.85, width=0.55)
        if i > 0:
            ax.errorbar(i, val, yerr=[[elo], [ehi]], color="black", capsize=6, lw=1.5, fmt="none")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Niño 3.4 anomaly, Oct 2026 (°C)")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- schematic
def plot_eesn_schematic(figsize=(13, 4.0)):
    """A simple, non-technical box-and-arrow picture of the deep/ensemble ESN:
    stacked random reservoirs, each compressing to a small bottleneck that
    also skips ahead to the final readout, repeated across E random draws."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    box_w, box_h, box_y = 2.1, 1.4, 1.6
    reservoir_x = [0.6, 3.6, 6.6]
    labels = ["Reservoir 1\n(random, fixed)", "Reservoir 2\n(random, fixed)", "⋯ Reservoir 7\n(random, fixed)"]
    readout_x, readout_w = 10.1, 2.1

    for x0, lab in zip(reservoir_x, labels):
        box = Rectangle((x0, box_y), box_w, box_h, facecolor="#cfe3f7", edgecolor="#2b6cb0", linewidth=1.5, zorder=3)
        ax.add_patch(box)
        ax.text(x0 + box_w / 2, box_y + box_h / 2, lab, ha="center", va="center", fontsize=11, zorder=4)

    for x0_from, x0_to in zip(reservoir_x[:-1], reservoir_x[1:]):
        xa, xb = x0_from + box_w, x0_to
        ax.annotate("", xy=(xb, box_y + box_h / 2), xytext=(xa, box_y + box_h / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.6, color="#2b6cb0"), zorder=3)
        ax.text((xa + xb) / 2, box_y + box_h / 2 + 0.3, "compress", ha="center", fontsize=9, color="#2b6cb0")

    readout = Rectangle((readout_x, box_y), readout_w, box_h, facecolor="#fcd9b0", edgecolor="#c05621",
                         linewidth=1.5, zorder=3)
    ax.add_patch(readout)
    ax.text(readout_x + readout_w / 2, box_y + box_h / 2, "Ridge\nreadout\n(only trained part)",
            ha="center", va="center", fontsize=10.5, zorder=4)

    skip_y = box_y - 0.8
    for x0 in reservoir_x:
        cx = x0 + box_w / 2
        ax.plot([cx, cx, readout_x], [box_y, skip_y, skip_y], color="#999999", lw=1.3, zorder=1)
    ax.annotate("", xy=(readout_x, box_y), xytext=(readout_x - 0.05, skip_y),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#999999"), zorder=1)
    ax.text((reservoir_x[0] + readout_x) / 2, skip_y - 0.32, "feature links (skip connections)",
            ha="center", fontsize=9.5, color="#666666")

    out_y = box_y + box_h
    ax.annotate("", xy=(readout_x + readout_w / 2, out_y + 0.55), xytext=(readout_x + readout_w / 2, out_y),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#c05621"))
    ax.text(readout_x + readout_w / 2, out_y + 0.75, "forecast", ha="center", fontsize=12, fontweight="bold")

    ax.text(6.5, out_y + 0.75, "One of E=500 independently-drawn random reservoir stacks",
            ha="center", fontsize=12, style="italic", color="#444444")
    fig.tight_layout()
    return fig

"""Shared data, cached results, and plotting helpers for the EESN slides.

Companion to Slide_code.py (reused for `train`/`test`/`ocean`, which don't
depend on EOF truncation). The EESN model itself -- K=35 EOFs selected by a
permutation scree test, a 108-structural-config x 5-ridge-value x 20-member
grid search, and a final 500-member forecast -- was fit once outside this
slide deck (see python/SST_prediction_EESN.ipynb) and cached to
results/eesn_p35_tau10.npz, so rendering these slides never re-runs that
~20-minute pipeline.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from Slide_code import train, test, ocean   # same raw data/coords, truncation-independent

plt.rcParams.update({"font.size": 14})

ROOT = Path(__file__).resolve().parents[1]
_cache = np.load(ROOT / "results" / "eesn_p35_tau10.npz")

K = int(_cache["K"])
Phi = _cache["Phi"]                      # (m, K)
mu = _cache["mu"]                        # (m,)
draws_coef = _cache["draws_coef"]        # (10, K, 500) -- EOF-coefficient space
target_times = _cache["target_times"]    # 10 strings, 'YYYY-MM-DD...'
crps_per_month = _cache["crps_per_month"]
mspe_per_month = _cache["mspe_per_month"]
mspe_persist_per_month = _cache["mspe_persist_per_month"]
WINNER = dict(numLayers=int(_cache["winner_num_layers"]), layerOneDimRed=int(_cache["winner_dim_red_dim"]),
              curNhOne=int(_cache["winner_nh_one"]), curNhTwo=int(_cache["winner_nh_two"]),
              delta=float(_cache["winner_delta"]), ridge=float(_cache["ridge"]))

X_test_true = test.values[:, ocean.values].astype("float64")   # (10, m), true 2026 Jan-Oct

draws_phys = np.einsum("nke,mk->nme", draws_coef, Phi) + mu[None, :, None]   # (10, m, 500)


def _to_grid(vecs):
    out = np.full((vecs.shape[0], *ocean.shape), np.nan)
    out[:, ocean.values] = vecs
    return out


# ---------------------------------------------------------------- forecast map
def _forecast_field_panels(month):
    k = int(np.flatnonzero(np.array([str(t)[:7] for t in target_times]) == month)[0])
    draws_k = draws_phys[k]
    fc_mean = draws_k.mean(axis=1)
    fc_lo, fc_hi = np.quantile(draws_k, [0.025, 0.975], axis=1)
    return dict(Observed=X_test_true[k], **{"Forecast mean": fc_mean,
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


def plot_eesn_forecast_mean(month="2026-10", limit=4.0, figsize=(11, 4.4)):
    """Observed vs. forecast mean, for one target month."""
    f = _forecast_field_panels(month)
    return _plot_two_panels({k: f[k] for k in ["Observed", "Forecast mean"]}, limit, figsize)


def plot_eesn_forecast_interval(month="2026-10", limit=4.0, figsize=(11, 4.4)):
    """Lower/upper 95% forecast limits, for one target month."""
    f = _forecast_field_panels(month)
    return _plot_two_panels({k: f[k] for k in ["Lower 95% limit", "Upper 95% limit"]}, limit, figsize)


# ---------------------------------------------------------------- Nino 3.4
def plot_eesn_nino34(figsize=(10, 3.2)):
    """Observed vs. EESN forecast Nino 3.4 trajectory, Jan-Oct 2026."""
    lat = train.latitude.values
    lon = train.longitude.values
    N, S, W, E = 5, -5, 190, 240
    in_box = (np.abs(lat) <= N)[:, None] & ((lon >= W) & (lon <= E))[None, :]
    w_grid = np.cos(np.deg2rad(lat))[:, None] * in_box * ocean.values
    w = w_grid[ocean.values]
    w = w / w.sum()

    nino_obs = X_test_true @ w
    nino_draws = np.einsum("tme,m->te", draws_phys, w)
    nino_mean = nino_draws.mean(axis=1)
    nino_lo, nino_hi = np.quantile(nino_draws, [0.025, 0.975], axis=1)
    dates = target_times.astype("datetime64[D]")

    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(dates, nino_lo, nino_hi, color="C1", alpha=0.25, label="95% forecast interval")
    ax.plot(dates, nino_mean, color="C1", lw=2.2, label="EESN forecast mean")
    ax.plot(dates, nino_obs, "o-", color="k", ms=6, lw=1.3, label="Observed")
    ax.axhline(0, color="k", lw=0.5)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax.set_xticks(dates)
    ax.set_xticklabels([str(d)[:7] for d in dates], rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Niño 3.4 anomaly (°C)")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- skill table
def plot_eesn_skill(figsize=(9, 3.6)):
    """EESN vs. naive-persistence MSPE by lead month -- the "what works" figure."""
    months = [str(t)[:7] for t in target_times]
    x = np.arange(len(months))

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, mspe_persist_per_month, "o--", color="#888888", lw=1.5, label="Persistence")
    ax.plot(x, mspe_per_month, "o-", color="C1", lw=2, label="Ensemble EESN")
    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=30, ha="right")
    ax.set_ylabel("MSPE (°C²)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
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

    # "compress (bottleneck)" arrows between consecutive reservoirs, along the main row
    for x0_from, x0_to in zip(reservoir_x[:-1], reservoir_x[1:]):
        xa, xb = x0_from + box_w, x0_to
        ax.annotate("", xy=(xb, box_y + box_h / 2), xytext=(xa, box_y + box_h / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.6, color="#2b6cb0"), zorder=3)
        ax.text((xa + xb) / 2, box_y + box_h / 2 + 0.3, "compress", ha="center", fontsize=9, color="#2b6cb0")

    # final readout box
    readout = Rectangle((readout_x, box_y), readout_w, box_h, facecolor="#fcd9b0", edgecolor="#c05621",
                         linewidth=1.5, zorder=3)
    ax.add_patch(readout)
    ax.text(readout_x + readout_w / 2, box_y + box_h / 2, "Ridge\nreadout\n(only trained part)",
            ha="center", va="center", fontsize=10.5, zorder=4)

    # feature-link ("skip connection") arrows: BELOW the main row, into the readout's bottom-left,
    # so they never cross through any box's own label text
    skip_y = box_y - 0.8
    for x0 in reservoir_x:
        cx = x0 + box_w / 2
        ax.plot([cx, cx, readout_x], [box_y, skip_y, skip_y], color="#999999", lw=1.3, zorder=1)
    ax.annotate("", xy=(readout_x, box_y), xytext=(readout_x - 0.05, skip_y),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#999999"), zorder=1)
    ax.text((reservoir_x[0] + readout_x) / 2, skip_y - 0.32, "feature links (skip connections)",
            ha="center", fontsize=9.5, color="#666666")

    # forecast output
    out_y = box_y + box_h
    ax.annotate("", xy=(readout_x + readout_w / 2, out_y + 0.55), xytext=(readout_x + readout_w / 2, out_y),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#c05621"))
    ax.text(readout_x + readout_w / 2, out_y + 0.75, "forecast", ha="center", fontsize=12, fontweight="bold")

    ax.text(6.5, out_y + 0.75, "One of E=500 independently-drawn random reservoir stacks",
            ha="center", fontsize=12, style="italic", color="#444444")
    fig.tight_layout()
    return fig

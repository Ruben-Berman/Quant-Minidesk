# -*- coding: utf-8 -*-
"""
WTI 1990-today — ARIMA(2,1,0)-EGARCH(1,1) event-anchored rolling forecast.

Rolling daily-ish origins from Jan 1990 to today (EIA WTI spot, same series
as FRED DCOILWTICO). Four panels:
  1. Price, Monte-Carlo forecast fan, VaR 5% + Expected Shortfall curves
     (drawn whenever the volatility half-life exceeds HL_TRIGGER — the
     model itself flags the Gulf War, GFC, COVID and 2022 energy shock).
  2. AR(2) CSS loss surface on the window's log returns (rotating).
  3. EGARCH(1,1) conditional volatility.
  4. Persistence trace over the full 1990-today timeline with the four
     event windows shaded; half-life read-out in the footer.
Background blends deep blue (calm) -> dark red (persistent volatility).

Speed-ramp: origins step DENSE_STRIDE days inside event windows and
SPARSE_STRIDE days elsewhere, so crises play out slowly and calm years
fly by. Output: wti_event_animation.mp4 (GIF fallback if ffmpeg missing).

Requires: pip install arch xlrd imageio-ffmpeg
"""
import os
import io
import urllib.request
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

# ── 1. Config ────────────────────────────────────────────────────────────────
WIN   = 500     # rolling estimation window (trading days)
H     = 30      # forecast horizon (days)
NSIM  = 2000    # Monte Carlo paths per frame
SCALE = 100.0   # rescale residuals for the EGARCH optimizer
FPS   = 12
DENSE_STRIDE  = 2     # origin step inside event windows
SPARSE_STRIDE = 15    # origin step elsewhere
HL_TRIGGER = 30.0     # half-life (days) that switches the VaR/ES overlay on
START = "1990-01-02"

EVENTS = [
    ("1990-07-02", "1991-04-30", "GULF WAR"),
    ("2008-08-01", "2009-06-30", "FINANCIAL CRISIS"),
    ("2020-02-03", "2020-09-30", "COVID CRASH"),
    ("2022-02-01", "2022-12-30", "ENERGY SHOCK"),
]

PHI_GRID = np.linspace(-0.25, 0.25, 25)
NEON, GLOW, VOL_COL, ES_COL = "#00E5FF", "#FF2E63", "#FFD700", "#FF9E3D"
GRID_COL         = "#1C2333"
BG_CALM, BG_RISK = "#0A1228", "#330A12"
SURF_CMAP = LinearSegmentedColormap.from_list(
    "neon", ["#00E5FF", "#7B2FFF", "#FF2E63"])

# ── 2. Data: EIA WTI spot (1986->today), cached locally ─────────────────────
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "wti_spot_cache.csv")
if os.path.exists(CACHE):
    ser = pd.read_csv(CACHE, index_col=0, parse_dates=True).squeeze()
else:
    url = "https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=60).read()
    d   = pd.ExcelFile(io.BytesIO(raw)).parse("Data 1", skiprows=2)
    ser = pd.Series(d.iloc[:, 1].values, index=pd.to_datetime(d.iloc[:, 0]),
                    name="WTI").dropna()
    ser.to_csv(CACHE)

ser   = ser[ser > 0]                  # April 2020 negative prints -> log NaN
dates = ser.index.values
price = ser.values
logp  = np.log(price)
N     = len(logp)
print(f"{N} observations, {ser.index[0].date()} to {ser.index[-1].date()}")

ev_idx = [(int(np.searchsorted(dates, np.datetime64(s))),
           int(np.searchsorted(dates, np.datetime64(e))), lab)
          for s, e, lab in EVENTS]

def in_event(i):
    for s, e, lab in ev_idx:
        if s <= i <= e:
            return s, e, lab
    return None

# Speed-ramped origin schedule (a sparse step never jumps over an event)
first = max(WIN, int(np.searchsorted(dates, np.datetime64(START))))
origins, i = [], first
while i < N - H:
    origins.append(i)
    nxt = i + (DENSE_STRIDE if in_event(i) else SPARSE_STRIDE)
    for s, e, _ in ev_idx:
        if i < s <= nxt:
            nxt = s
            break
    i = nxt
print(f"{len(origins)} frames  (~{len(origins)/FPS:.0f}s at {FPS} fps)")

# ── 3. Vectorised AR(2) CSS loss surface ─────────────────────────────────────
def css_surface(r, grid):
    y3, y2, y1 = r[2:], r[1:-1], r[:-2]
    s33, s22, s11 = (y3**2).sum(), (y2**2).sum(), (y1**2).sum()
    s23, s13, s12 = (y3*y2).sum(), (y3*y1).sum(), (y2*y1).sum()
    A, B = np.meshgrid(grid, grid, indexing="ij")
    return (s33 + A**2*s22 + B**2*s11
            - 2*A*s23 - 2*B*s13 + 2*A*B*s12)

# ── 4. Pre-compute rolling fits (warm-started) ───────────────────────────────
frames, betas = [], []
prev_ar = prev_eg = None
print("Step 1/2 — rolling ARIMA(2,1,0)-EGARCH(1,1) fits...")
for k, te in enumerate(origins):
    ws  = te - WIN + 1
    win = logp[ws:te + 1]

    try:
        fit = ARIMA(win, order=(2, 1, 0)).fit(start_params=prev_ar)
    except Exception:
        fit = ARIMA(win, order=(2, 1, 0)).fit()
    prev_ar = fit.params
    phi1, phi2 = fit.params[0], fit.params[1]
    resid = fit.resid[2:]

    # Volatility model with escalating fallbacks: boundary or numerically
    # exploded fits (beta ~ 1, sigma blow-ups) are rejected and refit.
    def vol_ok(b, sig):
        return (np.isfinite(b) and 0.0 < b < 0.9995
                and np.all(np.isfinite(sig)) and sig.max() < 1.0)

    eg, beta = None, np.nan
    scaled = resid * SCALE
    for attempt in ("warm", "cold", "t", "gjr"):
        try:
            if attempt == "warm":
                if prev_eg is None:
                    continue
                cand = arch_model(scaled, mean="Zero", vol="EGARCH",
                                  p=1, o=1, q=1, dist="skewt"
                                  ).fit(disp="off", starting_values=prev_eg)
                b = float(cand.params["beta[1]"])
            elif attempt == "cold":
                cand = arch_model(scaled, mean="Zero", vol="EGARCH",
                                  p=1, o=1, q=1, dist="skewt").fit(disp="off")
                b = float(cand.params["beta[1]"])
            elif attempt == "t":
                cand = arch_model(scaled, mean="Zero", vol="EGARCH",
                                  p=1, o=1, q=1, dist="t").fit(disp="off")
                b = float(cand.params["beta[1]"])
            else:   # GJR-GARCH; persistence = alpha + gamma/2 + beta
                cand = arch_model(scaled, mean="Zero", vol="GARCH",
                                  p=1, o=1, q=1, dist="skewt").fit(disp="off")
                b = float(cand.params["alpha[1]"]
                          + 0.5 * cand.params["gamma[1]"]
                          + cand.params["beta[1]"])
            sig = cand.conditional_volatility / SCALE
            if vol_ok(b, sig):
                eg, beta, sig_hist = cand, b, sig
                prev_eg = (cand.params.values
                           if attempt in ("warm", "cold") else None)
                break
        except Exception:
            continue

    if eg is not None:
        fc       = eg.forecast(horizon=H, method="simulation",
                               simulations=NSIM)
        sigma_fc = np.sqrt(fc.variance.values[-1, 0]) / SCALE
        innov    = fc.simulations.values[-1] / SCALE
    else:                                   # crisis-era convergence fallback
        sd       = resid.std()
        sig_hist = np.full(len(resid), sd)
        sigma_fc = sd
        innov    = np.random.default_rng(k).normal(0, sd, (NSIM, H))
        prev_eg  = None

    innov = np.clip(innov, -1.0, 1.0)       # cap at +/-100% daily log move
    half_life = np.log(0.5) / np.log(beta) if 0 < beta < 1 else np.inf

    # Monte Carlo: AR(2) recursion on log returns, EGARCH innovations
    r = np.diff(win)
    prev1 = np.full(NSIM, r[-1])
    prev2 = np.full(NSIM, r[-2])
    paths = np.empty((NSIM, H))
    for t in range(H):
        step = phi1 * prev1 + phi2 * prev2 + innov[:, t]
        paths[:, t] = step
        prev2, prev1 = prev1, step
    pp   = np.exp(logp[te] + np.cumsum(paths, axis=1))
    pct  = np.percentile(pp, [5, 25, 50, 75, 95], axis=0)
    ntail = max(1, int(0.05 * NSIM))        # ES 5% = mean of the worst 5%
    es5   = np.sort(pp, axis=0)[:ntail].mean(axis=0)

    frames.append(dict(
        te=te, ws=ws, phi1=phi1, phi2=phi2, beta=beta,
        half_life=half_life, sig_hist=sig_hist, sigma_fc=sigma_fc,
        pct=pct, es5=es5, css=css_surface(r, PHI_GRID),
    ))
    betas.append(beta)
    if (k + 1) % 10 == 0 or k == 0:
        d = pd.Timestamp(dates[te]).date()
        print(f"  {k+1:4d} / {len(origins)}   {d}   beta="
              f"{beta if np.isfinite(beta) else float('nan'):.3f}")

betas = np.array(betas)
origin_arr = np.array(origins)

# ── 5. Theme helpers ─────────────────────────────────────────────────────────
def blend(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple(a + (b - a) * np.clip(t, 0, 1))

def risk_level(hl):
    """0 = calm blue, 1 = full red; ramps over half-life 10 -> 60 days."""
    if not np.isfinite(hl):         # boundary/failed fits only in crises
        return 1.0
    return float(np.clip((hl - 10.0) / (60.0 - 10.0), 0, 1))

BETA_LINE = float(np.exp(np.log(0.5) / HL_TRIGGER))   # beta at HL_TRIGGER

year_starts = np.array(
    [0] + [i for i in range(1, N)
           if pd.Timestamp(dates[i]).year != pd.Timestamp(dates[i-1]).year])
year_labels = [str(pd.Timestamp(dates[i]).year) for i in year_starts]

def style_axis(ax, lo, hi, every=1):
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors="gray", labelsize=7, length=0)
    ax.grid(axis="y", color=GRID_COL, lw=0.8)
    m = [(i, l) for i, l in zip(year_starts, year_labels)
         if lo <= i <= hi and int(l) % every == 0]
    ax.set_xticks([i for i, _ in m])
    ax.set_xticklabels([l for _, l in m])

# smoothed (anti-jitter) y-limits, persists across frames
ylim_state = {}
def smooth_ylim(key, lo, hi, alpha=0.20):
    if key not in ylim_state:
        ylim_state[key] = [lo, hi]
    st = ylim_state[key]
    st[0] += alpha * (lo - st[0])
    st[1] += alpha * (hi - st[1])
    return st[0], st[1]

# ── 6. Render ────────────────────────────────────────────────────────────────
print("Step 2/2 — rendering frames...")
fig = plt.figure(figsize=(6.4, 11.6), dpi=100)
gs  = fig.add_gridspec(4, 1, height_ratios=[1.45, 1.0, 0.75, 0.75],
                       hspace=0.42, left=0.13, right=0.95,
                       top=0.96, bottom=0.05)
ax1  = fig.add_subplot(gs[0])
ax3d = fig.add_subplot(gs[1], projection="3d")
ax2  = fig.add_subplot(gs[2])
ax4  = fig.add_subplot(gs[3])

# Movie writers freeze the figure facecolor once at save start, so the
# regime colour is painted by a figure-level rectangle redrawn every frame.
from matplotlib.patches import Rectangle
bg_rect = Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                    facecolor=BG_CALM, zorder=-10)
fig.add_artist(bg_rect)

# Watermark — created once. draw() must NOT call fig.texts.clear() or this
# (and the footer) get wiped every frame.
watermark = fig.text(0.015, 0.52, "@Ruben-Berman", color="white",
                     fontsize=20, alpha=0.35, ha="left", va="center",
                     rotation=90, zorder=100)

# Persistent footer, updated in place each frame instead of re-created.
footer = fig.text(0.5, 0.012, "", ha="center", fontsize=8.5,
                  fontweight="bold")

def draw(i):
    f, te = frames[i], frames[i]["te"]
    t = risk_level(f["half_life"])
    bg = blend(BG_CALM, BG_RISK, t)
    fig.patch.set_facecolor(bg)     # GIF writer reads the canvas directly
    bg_rect.set_facecolor(bg)
    x0, x_hi = te - 400, te + H + 12
    date_str = pd.Timestamp(dates[te]).strftime("%b %Y").upper()

    # ── Panel 1: price + fan + VaR/ES ───────────────────────────────────────
    ax1.clear()
    xs  = np.arange(max(0, x0), te + 1)
    fut = np.arange(te, min(x_hi, N))
    hx  = np.arange(te + 1, te + 1 + H)
    vis_lo = max(min(price[xs].min(), f["pct"][0].min(), f["es5"].min()),
                 price[xs].min() * 0.25)
    vis_hi = min(max(price[xs].max(), f["pct"][4].max()),
                 price[xs].max() * 2.0)
    ylo, yhi = smooth_ylim("price", vis_lo * 0.93, vis_hi * 1.07)
    style_axis(ax1, max(0, x0), x_hi)
    ax1.plot(fut, price[fut], color="white", alpha=0.18, lw=1.2)
    ax1.axvline(te, ls="--", color="gray", lw=1, alpha=0.6)
    ax1.plot(xs, price[xs], color=NEON, lw=6, alpha=0.22)
    ax1.plot(xs, price[xs], color=NEON, lw=1.8)
    ax1.fill_between(hx, f["pct"][0], f["pct"][4], color=NEON, alpha=0.18)
    ax1.fill_between(hx, f["pct"][1], f["pct"][3], color=NEON, alpha=0.32)
    ax1.plot(hx, f["pct"][2], color="white", lw=1, alpha=0.7)
    risk_on = (not np.isfinite(f["beta"])) or f["half_life"] >= HL_TRIGGER
    if risk_on:
        ax1.plot(hx, f["pct"][0], color=GLOW, lw=2, ls="--")
        ax1.plot(hx, f["es5"], color=ES_COL, lw=1.6, ls=":")
        ax1.text(hx[-1], f["pct"][0][-1], " VaR 5%", color=GLOW,
                 fontsize=7, fontweight="bold", va="center", clip_on=True)
        ax1.text(hx[-1], f["es5"][-1], " ES 5%", color=ES_COL,
                 fontsize=7, fontweight="bold", va="top", clip_on=True)
    ax1.scatter([te], [price[te]], s=220, color=GLOW, alpha=0.35, zorder=5)
    ax1.scatter([te], [price[te]], s=45, color=GLOW, zorder=6)
    ev = in_event(te)
    if ev:
        s, e, lab = ev
        fade = min((te - s) / 8.0, (e - te) / 8.0, 1.0)
        ax1.text(0.02, 0.90, f"▌ {lab}", transform=ax1.transAxes,
                 color=GLOW, fontsize=10, fontweight="bold",
                 alpha=max(0.0, fade))
    ax1.text(0.98, 0.90, date_str, transform=ax1.transAxes, ha="right",
             color="white", fontsize=11, fontweight="bold", alpha=0.85)
    ax1.set_xlim(x0, x_hi)
    ax1.set_ylim(ylo, yhi)
    ax1.set_ylabel("Price ($)", color="gray", fontsize=8)
    ax1.set_title("WTI  —  ARIMA(2,1,0)-EGARCH(1,1) ROLLING FORECAST",
                  color="white", fontsize=9.5, fontweight="bold", pad=10)

    # ── Panel 2: AR(2) CSS loss surface ─────────────────────────────────────
    ax3d.clear()
    ax3d.set_facecolor("none")
    zz = np.log(np.maximum(f["css"], 1e-10))
    zz = np.minimum(zz, np.quantile(zz, 0.97))
    A, B = np.meshgrid(PHI_GRID, PHI_GRID, indexing="ij")
    ax3d.plot_surface(A, B, zz, cmap=SURF_CMAP, linewidth=0,
                      antialiased=True, alpha=0.95)
    i1 = np.abs(PHI_GRID - f["phi1"]).argmin()
    i2 = np.abs(PHI_GRID - f["phi2"]).argmin()
    ax3d.scatter([f["phi1"]], [f["phi2"]], [zz[i1, i2]],
                 s=160, color=GLOW, alpha=0.4, depthshade=False)
    ax3d.scatter([f["phi1"]], [f["phi2"]], [zz[i1, i2]],
                 s=40, color=GLOW, depthshade=False)
    ax3d.view_init(elev=22, azim=(20 + i * 0.5) % 360)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis.label.set_color("gray")
        axis.label.set_size(7)
    ax3d.tick_params(colors="gray", labelsize=6)
    ax3d.set_xlabel("phi1"); ax3d.set_ylabel("phi2")
    ax3d.set_zlabel("log CSS")
    ax3d.set_title(f"AR(2) LOSS  φ₁={f['phi1']:.3f}  φ₂={f['phi2']:.3f}",
                   color="white", fontsize=9, fontweight="bold")

    # ── Panel 3: conditional volatility ─────────────────────────────────────
    ax2.clear()
    sig = f["sig_hist"]
    vx  = np.arange(f["ws"] + 2, f["ws"] + 2 + len(sig))
    m   = vx >= max(0, x0)
    vhi = min(max(sig[m].max(), f["sigma_fc"]) * 1.25, 0.30)
    vlo, vhi = smooth_ylim("vol", 0.0, vhi)
    style_axis(ax2, max(0, x0), x_hi)
    ax2.plot(vx[m], sig[m], color=VOL_COL, lw=5, alpha=0.22)
    ax2.plot(vx[m], sig[m], color=VOL_COL, lw=1.6)
    ax2.axvline(te, ls="--", color="gray", lw=1, alpha=0.6)
    ax2.scatter([te + 1], [f["sigma_fc"]], s=220, color=GLOW,
                alpha=0.35, zorder=5)
    ax2.scatter([te + 1], [f["sigma_fc"]], s=45, color=GLOW, zorder=6)
    ax2.set_xlim(x0, x_hi)
    ax2.set_ylim(0.0, vhi)
    ax2.set_ylabel("σ (daily)", color="gray", fontsize=8)
    ax2.set_title("EGARCH(1,1) CONDITIONAL VOLATILITY",
                  color="white", fontsize=9.5, fontweight="bold")

    # ── Panel 4: persistence trace, 1990 -> today ───────────────────────────
    ax4.clear()
    style_axis(ax4, first, N, every=5)
    for s, e, lab in ev_idx:
        ax4.axvspan(s, e, color=GLOW, alpha=0.10)
        ax4.text((s + e) / 2, 1.015, lab.split()[0], ha="center",
                 color=GLOW, fontsize=5.5, alpha=0.8)
    ax4.axhline(BETA_LINE, ls="--", color=GLOW, lw=0.9, alpha=0.6)
    ax4.plot(origin_arr[:i + 1], betas[:i + 1], color="white",
             lw=1.3, alpha=0.85)
    if np.isfinite(f["beta"]):
        ax4.scatter([te], [f["beta"]], s=160, color=GLOW, alpha=0.4, zorder=5)
        ax4.scatter([te], [f["beta"]], s=35, color=GLOW, zorder=6)
    ax4.axvline(te, ls="--", color="gray", lw=0.8, alpha=0.5)
    ax4.set_xlim(first, N)
    ax4.set_ylim(0.85, 1.02)
    ax4.set_ylabel("β", color="gray", fontsize=8)
    ax4.set_title("EGARCH PERSISTENCE β  (event windows shaded)",
                  color="white", fontsize=9.5, fontweight="bold")

    hl = f["half_life"]
    hl_txt = (f"{hl:.1f} DAYS" if np.isfinite(hl) else "∞")
    beta_txt = f"{f['beta']:.3f}" if np.isfinite(f["beta"]) else "—"
    regime = (f"HALF-LIFE ≥ {HL_TRIGGER:.0f}D — VaR + ES ACTIVE" if risk_on
              else "LOW PERSISTENCE")
    footer.set_text(f"β = {beta_txt}    HALF-LIFE = {hl_txt}    {regime}")
    footer.set_color(blend("#8899AA", GLOW, t))

# hold the final frame for ~2 s
order = list(range(len(frames))) + [len(frames) - 1] * (2 * FPS)
anim  = FuncAnimation(fig, lambda j: draw(order[j]), frames=len(order))

try:
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = \
        imageio_ffmpeg.get_ffmpeg_exe()
    # -pix_fmt yuv420p is required for the file to play in QuickTime,
    # browsers and PowerPoint; without it h264 output is rejected/corrupt.
    # The dimensions must be even for yuv420p — figsize*dpi = 640x1160 is.
    writer = FFMpegWriter(fps=FPS, bitrate=3000,
                          extra_args=["-pix_fmt", "yuv420p"])
    out = "wti_event_animation.mp4"
except Exception:
    writer, out = PillowWriter(fps=FPS), "wti_event_animation.gif"

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), out)
anim.save(out, writer=writer)
print(f"Done — saved to {out}")

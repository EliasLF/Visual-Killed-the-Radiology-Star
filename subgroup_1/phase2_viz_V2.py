"""
phase2_viz.py - plotting for the Phase 2 analyses.

Design: one categorical order (colour follows the *entity*, e.g. a group keeps its colour in every figure),
one-hue sequential ramp for magnitude, blue<->red with a grey midpoint for signed values, recessive grid,
thin marks, direct labels where there is room. Everything returns the matplotlib Figure.

Call ``use_style()`` once (the notebook does). ``use_style(dark=True)`` for a dark theme.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from open_clip.tokenizer import HFTokenizer
from open_clip.model import CLIP
from torchvision.transforms.transforms import Compose
from typing import Callable
import torch
from PIL.Image import Image

# --------------------------------------------------------------------------- #
# palette (validated categorical order; blue sequential; blue<->red diverging)
# --------------------------------------------------------------------------- #
CAT = ["#257de0", "#f47230", "#00b894", "#ee7fac", "#f2a600", "#008a17", "#6a4ce2", "#ec4647"]
CAT_DARK = ["#338ced", "#e76624", "#00a888", "#e24d8b", "#d28e05", "#0aac23", "#9887ef", "#eb6263"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK = {"light": dict(text="#191919", muted="#666666", grid="#e6e6e6", surface="#ffffff", mid="#efefef"),
       "dark": dict(text="#efefef", muted="#9c9c9c", grid="#2e2e2e", surface="#191919", mid="#383838")}
_THEME = "light"

# a fixed, name-stable colour per well-known group so figures agree with each other
GROUP_COLOR = {"true_positive": CAT[0], "false_positive": CAT[1], "false_negative": CAT[2],
               "tp": CAT[0], "fp": CAT[1], "fn": CAT[2], "high_sim": CAT[0], "low_sim": CAT[1],
               "correct": CAT[0], "error": CAT[1]}


def color_for(name: str, i: int = 0) -> str:
    pal = CAT_DARK if _THEME == "dark" else CAT
    return GROUP_COLOR.get(str(name).lower(), pal[i % len(pal)])


def use_style(dark: bool = False, dpi: int = 110):
    global _THEME
    _THEME = "dark" if dark else "light"
    k = INK[_THEME]
    mpl.rcParams.update({
        "figure.dpi": dpi, "savefig.dpi": 200, "figure.facecolor": k["surface"], "axes.facecolor": k["surface"],
        "savefig.facecolor": k["surface"], "text.color": k["text"], "axes.labelcolor": k["muted"],
        "axes.edgecolor": k["grid"], "xtick.color": k["muted"], "ytick.color": k["muted"],
        "axes.titlecolor": k["text"], "axes.titleweight": "bold", "axes.titlesize": 11,
        "axes.titlelocation": "left", "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": k["grid"],
        "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 8.5, "font.size": 9.5,
        "axes.prop_cycle": mpl.cycler(color=CAT_DARK if dark else CAT),
    })


use_style()


def seq_cmap(name: str = "seq") -> LinearSegmentedColormap:
    cols = SEQ[::-1] if _THEME == "dark" else SEQ
    return LinearSegmentedColormap.from_list(name, cols)


def div_cmap() -> LinearSegmentedColormap:
    mid = INK[_THEME]["mid"]
    return LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", mid, "#f18a8a", "#dc3c3d"])


def overlay_cmap(max_alpha: float = 0.85, color: str = "blue") -> ListedColormap:
    """Ramp toward ``color`` as values rise; accepts any Matplotlib color."""
    rgba = np.array([mpl.colors.to_rgba(c) for c in LinearSegmentedColormap.from_list("o", ["white", color])(np.linspace(0, 1, 256))])
    rgba[:, 3] = np.linspace(0, max_alpha, 256) ** 1.2
    return ListedColormap(rgba)


def _panel_label(ax, text, size=9):
    ax.text(0.0, 1.02, text, transform=ax.transAxes, fontsize=size, fontweight="bold", va="bottom")


# --------------------------------------------------------------------------- #
# 1. saliency
# --------------------------------------------------------------------------- #
def show_overlay(ax, image, sal, alpha: float = 0.85, contour: bool = False, floor: float = 0.3, color: str = "blue"):
    """
    Draw ``image`` (PIL, already the model's 224 crop) with a (g,g) saliency map on top.
    Values below ``floor`` (of the per-map min-max range) stay transparent so diffuse maps do not wash out the image.
    """
    from phase2_hooks import upsample_map
    if not isinstance(image, np.ndarray):
        image = np.asarray(image.convert("RGB"))
    ax.imshow(image)
    up = upsample_map(sal, image.shape[:2])
    up = np.clip((up - floor) / (1 - floor), 0, 1)
    ax.imshow(up, cmap=overlay_cmap(alpha, color), vmin=0, vmax=1)
    if contour:
        ax.contour(up, levels=[0.6, 0.8], colors=["#ffffff"], linewidths=0.8)
    ax.set_axis_off()


def plot_saliency_grid(images: Sequence, maps_by_method: Mapping[str, np.ndarray], row_labels: Sequence[str] | None = None,
                       scores: Sequence[float] | None = None, figsize_per: float = 2.3, suptitle: str | None = None, 
                       contour: bool = False, color: str = "blue", show_original: bool = False):
    """Rows = images, columns = [original] + one column per method (overlay). ``images`` = insp.view(...) crops."""
    methods = list(maps_by_method)
    n = len(images)
    fig, axes = plt.subplots(n, len(methods) + (1 if show_original else 0), 
                             figsize=(figsize_per * (len(methods) + (1 if show_original else 0)), figsize_per * n + 0.4),
                             squeeze=False)
    if show_original:
        for i, im in enumerate(images):
            axes[i, 0].imshow(im)
            axes[i, 0].set_axis_off()
            axes[i, 0].set_title("original", fontsize=9.5)
    offset = 1 if show_original else 0
    for i, im in enumerate(images):
        for j, m in enumerate(methods):
            show_overlay(axes[i, j + offset], im, maps_by_method[m][i], contour=contour, color=color)
            if i == 0:
                axes[i, j + offset].set_title(m, fontsize=9.5)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_group_mean_saliency(maps_by_group: Mapping[str, np.ndarray], diff: tuple[str, str] | None = None,
                             method: str = ""):
    """
    Average saliency map per group (n shown), plus the signed difference map of ``diff=(a, b)``.
    Consistency across many examples is the claim here, not a single hand-picked map.
    """
    groups = list(maps_by_group)
    ncol = len(groups) + (1 if diff else 0)
    fig, axes = plt.subplots(1, ncol, figsize=(2.9 * ncol + 0.6, 3.1), squeeze=False)
    axes = axes[0]
    means = {g: np.mean(m, 0) for g, m in maps_by_group.items()}
    vmax = max(v.max() for v in means.values())
    for ax, g in zip(axes, groups):
        im = ax.imshow(means[g], cmap=seq_cmap(), vmin=0, vmax=vmax)
        ax.set_title(f"{g}  (n={len(maps_by_group[g])})", fontsize=9.5)
        ax.set_axis_off()
    fig.colorbar(im, ax=axes[:len(groups)], fraction=0.025, pad=0.02, label="mean saliency")
    if diff:
        a, b = diff
        d = means[a] - means[b]
        lim = np.abs(d).max() + 1e-12
        ax = axes[-1]
        im2 = ax.imshow(d, cmap=div_cmap(), vmin=-lim, vmax=lim)
        ax.set_title(f"{a} - {b}", fontsize=9.5)
        ax.set_axis_off()
        fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.02, label="difference")
    fig.suptitle(f"Mean saliency by group {('(' + method + ')') if method else ''}", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    return fig


def plot_stat_distributions(stats_by_group: Mapping[str, "pd.DataFrame"], columns: Sequence[str],
                            titles: Mapping[str, str] | None = None, ncols: int = 4):
    """Small multiples: one panel per saliency statistic; box (IQR) + individual points per group."""
    groups = list(stats_by_group)
    ncols = min(ncols, len(columns))
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.0 * nrows), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, c in zip(axes.ravel(), columns):
        for i, g in enumerate(groups):
            v = stats_by_group[g][c].dropna().values
            col = color_for(g, i)
            ax.boxplot([v], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.2),
                       medianprops=dict(color=col, linewidth=2), whiskerprops=dict(color=col),
                       capprops=dict(color=col))
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.7, edgecolor="none")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{g}\n(n={len(stats_by_group[g])})" for g in groups], fontsize=8)
        ax.set_title((titles or {}).get(c, c))
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[len(columns):]:
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def plot_method_agreement(maps_by_method: Mapping[str, np.ndarray]):
    """Mean Spearman rank correlation between saliency methods over all images (do the techniques agree?)."""
    from scipy.stats import spearmanr
    names = list(maps_by_method)
    k = len(names)
    M = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            r = [spearmanr(a.ravel(), b.ravel())[0] for a, b in zip(maps_by_method[names[i]], maps_by_method[names[j]])]
            M[i, j] = M[j, i] = np.nanmean(r)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(M, cmap=seq_cmap(), vmin=0, vmax=1)
    ax.set_xticks(range(k)); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticks(range(k)); ax.set_yticklabels(names)
    ax.grid(False)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.55 else INK[_THEME]["text"])
    ax.set_title("Agreement between saliency methods (Spearman)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig, M


def plot_deletion_curves(curves: Mapping[str, np.ndarray], random_curve: np.ndarray | None = None):
    """
    ``curves[name]`` (n_images, n_points+1). Mean +/- IQR band of the similarity as the top-ranked patches are removed.
    A faithful map falls faster than the random-order baseline.
    """
    fig, ax = plt.subplots(figsize=(6.2, 4))
    allc = dict(curves)
    if random_curve is not None:
        allc["random order"] = random_curve
    for i, (n, c) in enumerate(allc.items()):
        x = np.linspace(0, 1, c.shape[1])
        col = INK[_THEME]["muted"] if n == "random order" else color_for(n, i)
        ax.plot(x, np.median(c, 0), color=col, label=n, ls="--" if n == "random order" else "-")
        ax.fill_between(x, np.percentile(c, 25, 0), np.percentile(c, 75, 0), color=col, alpha=0.12, linewidth=0)
    ax.set_xlabel("fraction of patches removed (most salient first)")
    ax.set_ylabel("image-text similarity")
    ax.set_title("Deletion test: does removing salient patches lower the score?")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_randomization_check(results: Mapping[str, dict]):
    """Cascading-randomisation sanity check: correlation with the original map should drop to ~0."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, (m, r) in enumerate(results.items()):
        x, y = r["randomized_blocks"], r["spearman"]
        col = color_for(m, i)
        ax.plot(x, np.nanmean(y, 1), "-o", color=col, label=m)
        ax.fill_between(x, np.nanmin(y, 1), np.nanmax(y, 1), color=col, alpha=0.1, linewidth=0)
    ax.axhline(0, color=INK[_THEME]["muted"], lw=0.8)
    ax.set_xlabel("# top blocks re-initialised randomly")
    ax.set_ylabel("Spearman vs. original map")
    ax.set_title("Sanity check: saliency must depend on the learned weights")
    ax.legend()
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# 2. attention
# --------------------------------------------------------------------------- #
def cls_attention_by_layer(insp, x) -> np.ndarray:
    """Head-averaged CLS -> patch attention for one preprocessed image (1,3,H,W) -> (L, g, g) (per-layer minmax)."""
    import torch
    with torch.no_grad(), insp.capture(attn=True) as cap:
        insp.model.encode_image(x[:1], normalize=True)
    maps = np.stack([a[0].mean(0)[0, insp.n_prefix:].reshape(insp.grid).cpu().numpy() for a in cap.attn])
    lo, hi = maps.reshape(len(maps), -1).min(1)[:, None, None], maps.reshape(len(maps), -1).max(1)[:, None, None]
    return (maps - lo) / (hi - lo + 1e-12)


def plot_cls_attention_layers(image, maps: np.ndarray, title: str = ""):
    """Grid: raw image + CLS attention of every block (early -> late). maps: (L, g, g)."""
    L = len(maps)
    ncol = 7 if L > 8 else L + 1
    nrow = int(np.ceil((L + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 2.1 * nrow), squeeze=False)
    axes.ravel()[0].imshow(image); axes.ravel()[0].set_title("input", fontsize=8.5)
    for l in range(L):
        show_overlay(axes.ravel()[l + 1], image, maps[l])
        axes.ravel()[l + 1].set_title(f"block {l + 1}", fontsize=8.5)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.suptitle(title or "CLS attention across depth (mean over heads)", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_attention_summary(summary: Mapping[str, np.ndarray]):
    """Layer x head heatmaps: CLS-attention entropy, share of CLS attention on patches, attention distance."""
    specs = [("cls_entropy", "CLS attention entropy (nats)"), ("cls_to_patch", "CLS attention on patches (share)"),
             ("mean_dist", "mean attention distance (patches)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for ax, (k, t) in zip(axes, specs):
        v = summary[k]                                       # (L, H)
        im = ax.imshow(v.T, cmap=seq_cmap(), aspect="auto", origin="lower")
        ax.set_xticks(range(v.shape[0])); ax.set_xticklabels(range(1, v.shape[0] + 1))
        ax.set_yticks(range(v.shape[1])); ax.set_yticklabels(range(v.shape[1]))
        ax.set_xlabel("block"); ax.set_ylabel("head"); ax.set_title(t, fontsize=10)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# 3. layer-wise representation analysis
# --------------------------------------------------------------------------- #
def plot_layerwise(curves: Mapping[str, np.ndarray], ylabel: str = "balanced accuracy",
                   title: str = "", chance: Mapping[str, float] | None = None, ylim=(0, 1.02),
                   xlabel: str = "layer (0 = embedding)"):
    """Line per attribute across layers with direct end labels. ``chance[name]`` draws a dashed reference."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = list(curves)
    L = len(next(iter(curves.values())))
    for i, n in enumerate(names):
        col = color_for(n, i)
        ax.plot(range(L), curves[n], "-o", color=col, markersize=4.5, label=n)
        if chance and n in chance:
            ax.axhline(chance[n], color=col, ls=":", lw=1.2)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_ylim(*ylim)
    ax.set_xticks(range(0, L, max(1, L // 13)))
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_cka(M: np.ndarray, title: str = "Layer-to-layer similarity (linear CKA)"):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    im = ax.imshow(M, cmap=seq_cmap(), vmin=0, vmax=1, origin="lower")
    ax.set_xlabel("layer"); ax.set_ylabel("layer"); ax.grid(False); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


def scatter_groups(coords: np.ndarray, labels: Sequence, title: str = "", ax=None, max_legend: int = 10,
                   s: float = 22, highlight: np.ndarray | None = None):
    """2-D scatter coloured by group (fixed order, at most 8 hues; rarer groups fold into 'other')."""
    labels = np.asarray(labels)
    vals, cnt = np.unique(labels, return_counts=True)
    top = list(vals[np.argsort(-cnt)][:len(CAT)])
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
    else:
        fig = ax.figure
    other = ~np.isin(labels, top)
    pal = CAT_DARK if _THEME == "dark" else CAT
    ax.scatter(*coords[other].T, s=s * 0.7, color=INK[_THEME]["muted"], alpha=0.3, edgecolor="none", label="other")
    for i, v in enumerate(top):
        m = labels == v
        ax.scatter(*coords[m].T, s=s, color=pal[i], alpha=0.8, edgecolor=INK[_THEME]["surface"], linewidth=0.5, label=str(v))
    if highlight is not None:
        ax.scatter(*coords[highlight].T, s=s * 3, facecolor="none", edgecolor=INK[_THEME]["text"], linewidth=1.2,
                   label="highlighted")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.1)
    return fig


# --------------------------------------------------------------------------- #
# 4. caption / token level
# --------------------------------------------------------------------------- #
def token_html(tokens: Sequence[str], scores: Sequence[float], special: Sequence[bool] | None = None,
               title: str = "") -> str:
    """Inline HTML: each word-piece shaded blue (raises similarity) or red (lowers it), symmetric scale."""
    s = np.asarray(scores, float)
    sp = np.zeros(len(s), bool) if special is None else np.asarray(special)
    lim = np.abs(s[~sp]).max() + 1e-12 if (~sp).any() else 1.0
    spans = []
    for t, v, p in zip(tokens, s, sp):
        if p:
            spans.append(f'<span style="color:#999;font-size:11px;margin-right:3px">{escape(t)}</span>')
            continue
        a = min(abs(v) / lim, 1) * 0.85
        rgb = "37,125,224" if v >= 0 else "220,60,61"
        spans.append(f'<span title="{v:+.4f}" style="background:rgba({rgb},{a:.2f});padding:2px 3px;margin:1px;'
                     f'border-radius:3px;display:inline-block;color:#191919">{escape(t.replace("##", ""))}</span>')
    head = f'<div style="font:600 12px sans-serif;margin:6px 0 2px;color:#666">{escape(title)}</div>' if title else ""
    return f'{head}<div style="font:14px/1.9 sans-serif;background:#fff;padding:6px 8px;border-radius:6px">{"".join(spans)}</div>'


def plot_token_attribution(results: Mapping[str, dict], max_tokens: int = 40):
    """
    ``results[method]`` = output of ``insp.token_attribution``. One row per method, bars per word-piece,
    each method's scores normalised by its largest absolute value so the *pattern* can be compared.
    """
    methods = list(results)
    first = results[methods[0]]
    keep = ~np.asarray(first["special"])
    toks = [t.replace("##", "~") for t, k in zip(first["tokens"], keep) if k][:max_tokens]
    n = len(toks)
    fig, axes = plt.subplots(len(methods), 1, figsize=(max(6, 0.38 * n + 1.5), 1.9 * len(methods) + 0.6),
                             sharex=True, squeeze=False)
    for ax, m in zip(axes[:, 0], methods):
        v = np.asarray(results[m]["scores"])[keep][:n]
        v = v / (np.abs(v).max() + 1e-12)
        ax.bar(range(n), v, color=[CAT[0] if x >= 0 else "#dc3c3d" for x in v], width=0.7)
        ax.axhline(0, color=INK[_THEME]["muted"], lw=0.8)
        ax.set_ylabel(m); ax.set_ylim(-1.05, 1.05); ax.grid(axis="x", visible=False)
    axes[-1, 0].set_xticks(range(n)); axes[-1, 0].set_xticklabels(toks, rotation=60, ha="right", fontsize=8.5)
    axes[0, 0].set_title("Which words drive the image-text similarity?  (blue: raises, red: lowers)")
    fig.tight_layout()
    return fig


def plot_ablation(rows: Mapping[str, Mapping[str, float]], metric: str = "mean_sim", baseline: str = "original",
                  ylabel: str = "", title: str = ""):
    """
    Dot plot of the change of ``metric`` relative to the original captions, one row per ablation variant.
    ``rows[variant][metric]``. The random-word control is drawn in grey: only effects beyond it mean something.
    """
    names = [k for k in rows if k != baseline]
    vals = np.array([rows[k][metric] - rows[baseline][metric] for k in names])
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(names) + 1.3))
    for r, i in enumerate(order):
        n = names[i]
        col = INK[_THEME]["muted"] if "random" in n else CAT[1] if vals[i] < 0 else CAT[0]
        ax.plot([0, vals[i]], [r, r], color=col, lw=2, alpha=0.6, solid_capstyle="round")
        ax.scatter(vals[i], r, s=60, color=col, zorder=3, edgecolor=INK[_THEME]["surface"], linewidth=1.5)
        ax.text(vals[i], r + 0.28, f"{vals[i]:+.3f}", ha="center", fontsize=8, color=INK[_THEME]["text"])
    ax.axvline(0, color=INK[_THEME]["muted"], lw=0.8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([names[i] for i in order])
    ax.set_xlabel(ylabel or f"change in {metric} vs. {baseline}")
    ax.set_title(title or "Effect of removing caption content"); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_category_mass(rows: Mapping[str, Mapping[str, float]], title: str = ""):
    """
    Dumbbell per word category: share of words (grey) -> share of |attribution| (blue).
    ``rows[cat] = {'word_share': .., 'mass_share': ..}`` (means over captions). Right of the grey dot = over-weighted.
    """
    cats = list(rows)
    fig, ax = plt.subplots(figsize=(6.2, 0.7 * len(cats) + 1.3))
    for r, c in enumerate(cats):
        w, m = rows[c]["word_share"], rows[c]["mass_share"]
        ax.plot([w, m], [r, r], color=CAT[0] if m >= w else CAT[1], lw=2.2, alpha=0.6, solid_capstyle="round")
        ax.scatter(w, r, s=55, color=INK[_THEME]["muted"], zorder=3, label="share of words" if r == 0 else None)
        ax.scatter(m, r, s=70, color=CAT[0] if m >= w else CAT[1], zorder=3,
                   label="share of attribution" if r == 0 else None)
        ax.text(max(w, m) + 0.01, r, f"x{m / max(w, 1e-9):.1f}", va="center", fontsize=8.5, color=INK[_THEME]["text"])
    ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, None); ax.set_xlabel("share"); ax.legend(loc="lower right")
    ax.set_title(title or "Do some word categories carry more attribution than their frequency?")
    fig.tight_layout()
    return fig


def plot_relation(x, y, xlabel: str, ylabel: str, title: str = ""):
    """Scatter with Spearman rho: use it to ask whether two techniques tell the same story per example."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    rho, p = spearmanr(x[ok], y[ok]) if ok.sum() > 2 else (np.nan, np.nan)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.scatter(x[ok], y[ok], s=24, color=CAT[0], alpha=0.65, edgecolor=INK[_THEME]["surface"], linewidth=0.5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title or f"Spearman rho = {rho:.2f} (p = {p:.3g}, n = {ok.sum()})")
    fig.tight_layout()
    return fig


def plot_effect_heatmap(table: "pd.DataFrame", title: str = "Group difference per saliency statistic and method"):
    """
    ``table`` from ``compare_table`` with an added 'method' column and ONE comparison group.
    Colour = rank-biserial effect size (red: group larger than reference, blue: smaller); * p<0.05, ** p<0.01.
    Rows that keep the same sign across methods are the robust findings.
    """
    stats = list(dict.fromkeys(table["stat"]))
    methods = list(dict.fromkeys(table["method"]))
    M = np.full((len(stats), len(methods)), np.nan)
    P = np.full_like(M, np.nan)
    for _, r in table.iterrows():
        M[stats.index(r["stat"]), methods.index(r["method"])] = r["rank_biserial"]
        P[stats.index(r["stat"]), methods.index(r["method"])] = r["p_value"]
    fig, ax = plt.subplots(figsize=(1.4 * len(methods) + 3.2, 0.42 * len(stats) + 1.6))
    im = ax.imshow(M, cmap=div_cmap(), vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods)
    ax.set_yticks(range(len(stats))); ax.set_yticklabels(stats); ax.grid(False)
    for i in range(len(stats)):
        for j in range(len(methods)):
            if np.isnan(M[i, j]):
                continue
            star = "**" if P[i, j] < 0.01 else "*" if P[i, j] < 0.05 else ""
            ax.text(j, i, f"{M[i, j]:+.2f}{star}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(M[i, j]) > 0.6 else INK[_THEME]["text"])
    ax.set_title(title, fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="rank-biserial effect")
    fig.tight_layout()
    return fig


def plot_image_explanations(insp, images: Sequence, text_emb, 
                            methods: Sequence[str] = ("rollout", "gradcam", "chefer"), occlusion: bool = False,
                            occlusion_kwargs: dict | None = None, agreement: bool = True, batch_size: int = 8,
                            suptitle: str | None = None) -> dict:
    """
    Saliency of every image in ``images`` (PIL list) w.r.t. its target text embedding, one row per image,
    one column per method, with the image-text similarity in each row label.

    text_emb: (N, E) one target per image, or (E,) one shared target.
    occlusion: also compute occlusion (one forward pass per window, ~10 s/image at window=3, stride=2).
    agreement: additionally draw the method-agreement matrix (Spearman, mean over the images shown).
    Returns {'maps': {method: (N,g,g)}, 'views': [PIL crops], 'scores': (N,), 'figures': [...]}.
    """
    import torch
    n = len(images)
    if text_emb.ndim == 1:
        text_emb = text_emb[None].expand(n, -1)
    res = insp.saliency_batch(images, text_emb, methods, batch_size=batch_size, progress=False)
    maps = dict(res["maps"])
    if occlusion:
        occ = insp.saliency_batch(images, text_emb, ["occlusion"], batch_size=1, progress=False,
                                  method_kwargs={"occlusion": occlusion_kwargs or {"window": 3, "stride": 2}})
        maps["occlusion"] = occ["maps"]["occlusion"]
    with torch.no_grad():
        scores = np.concatenate([insp._score(insp.prep(images[i:i + batch_size]), text_emb[i:i + batch_size].to(insp.device)).cpu().numpy()
                                 for i in range(0, n, batch_size)])
    figs = [plot_saliency_grid(res["views"], maps, scores=scores, suptitle=suptitle)]
    if agreement and len(maps) > 1:
        figs.append(plot_method_agreement(maps)[0])
    return {"maps": maps, "views": res["views"], "scores": scores, "figures": figs}


def calc_maps(insp, images: Sequence, text_emb, 
                            methods: Sequence[str] = ("rollout", "gradcam", "chefer"), occlusion: bool = False,
                            occlusion_kwargs: dict | None = None, batch_size: int = 8) -> dict:
    """
    Saliency of every image in ``images`` (PIL list) w.r.t. its target text embedding, one row per image,
    one column per method, with the image-text similarity in each row label.

    text_emb: (N, E) one target per image, or (E,) one shared target.
    occlusion: also compute occlusion (one forward pass per window, ~10 s/image at window=3, stride=2).
    agreement: additionally draw the method-agreement matrix (Spearman, mean over the images shown).
    Returns {'maps': {method: (N,g,g)}, 'views': [PIL crops], 'scores': (N,), 'figures': [...]}.
    """
    import torch
    n = len(images)
    if text_emb.ndim == 1:
        text_emb = text_emb[None].expand(n, -1)
    res = insp.saliency_batch(images, text_emb, methods, batch_size=batch_size, progress=False)
    maps = dict(res["maps"])
    if occlusion:
        occ = insp.saliency_batch(images, text_emb, ["occlusion"], batch_size=1, progress=False,
                                  method_kwargs={"occlusion": occlusion_kwargs or {"window": 3, "stride": 2}})
        maps["occlusion"] = occ["maps"]["occlusion"]
    return res['views'], maps


from dash import Dash, dcc, html, Input, Output
import phase2_hooks as H

def visualize_token_attribution(
        image_embedding: torch.Tensor, caption: str, model: CLIP, 
        tokenizer: HFTokenizer, preprocess: Callable[[Image], torch.Tensor], 
        saliency_method: str = "ig", ig_steps: int = 24) -> html.Div:
    # saliency_method = "ig", "gxi", or "occlusion"
    device = image_embedding.device

    insp = H.BiomedClipInspector(model, tokenizer, preprocess, device=device)

    image_embedding = torch.nn.functional.normalize(
        image_embedding.reshape(1, -1).to(device),
        dim=-1,
    )

    attribution = insp.token_attribution(
        caption,
        image_embedding,
        method=saliency_method,
        n_steps=ig_steps,
    )

    # Get character offsets from the underlying Hugging Face tokenizer so the
    # highlighted spans preserve the original caption's spelling and spacing.
    token_ids, token_mask = insp.tokenize([caption])
    active_ids = token_ids[0][token_mask[0].bool()].tolist()
    encoded = tokenizer.tokenizer(
        caption,
        truncation=True,
        max_length=insp.context_length,
        return_offsets_mapping=True,
    )
    if encoded["input_ids"] != active_ids:
        raise ValueError("Tokenizer IDs differ; cannot safely align token scores to caption text.")

    offsets = encoded["offset_mapping"]
    scores = attribution["scores"]
    special = attribution["special"]
    if not (len(offsets) == len(scores) == len(special)):
        raise ValueError("Token offsets and attribution scores have different lengths.")

    max_abs_score = float(np.max(np.abs(scores))) if len(scores) else 0.0
    parts = []
    cursor = 0

    for (start, end), score, is_special in zip(offsets, scores, special):
        if is_special or end <= start:
            continue

        parts.append(caption[cursor:start])
        magnitude = abs(float(score)) / max_abs_score if max_abs_score else 0.0
        alpha = 0.0 if magnitude == 0 else 0.08 + 0.77 * magnitude
        color = "37,125,224" if score >= 0 else "220,60,61"
        parts.append(html.Span(
            caption[start:end],
            title=f"contribution: {score:+.5f}",
            style={
                "backgroundColor": f"rgba({color}, {alpha:.3f})",
                "borderRadius": "3px",
            },
        ))
        cursor = end

    parts.append(caption[cursor:])

    return html.Div(parts, style={"fontSize": "16px", "lineHeight": 2})

def calc_token_attribution(
        image_embedding: torch.Tensor, caption: str, model: CLIP, 
        tokenizer: HFTokenizer, preprocess: Callable[[Image], torch.Tensor], 
        saliency_method: str = "ig", ig_steps: int = 24) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    # saliency_method = "ig", "gxi", or "occlusion"
    device = image_embedding.device

    insp = H.BiomedClipInspector(model, tokenizer, preprocess, device=device)

    image_embedding = torch.nn.functional.normalize(
        image_embedding.reshape(1, -1).to(device),
        dim=-1,
    )

    attribution = insp.token_attribution(
        caption,
        image_embedding,
        method=saliency_method,
        n_steps=ig_steps,
    )

    # Get character offsets from the underlying Hugging Face tokenizer so the
    # highlighted spans preserve the original caption's spelling and spacing.
    token_ids, token_mask = insp.tokenize([caption])
    active_ids = token_ids[0][token_mask[0].bool()].tolist()
    encoded = tokenizer.tokenizer(
        caption,
        truncation=True,
        max_length=insp.context_length,
        return_offsets_mapping=True,
    )
    #if encoded["input_ids"] != active_ids:
    #    raise ValueError("Tokenizer IDs differ; cannot safely align token scores to caption text.")

    offsets = encoded["offset_mapping"]
    scores = attribution["scores"]
    special = attribution["special"]
    if not (len(offsets) == len(scores) == len(special)):
        raise ValueError("Token offsets and attribution scores have different lengths.")
    return offsets, scores, special

def visualize_token_attribution_precomputed(
    caption: str, offsets: list[tuple[int, int]], 
    scores: np.ndarray, special: np.ndarray
) -> html.Div:
    if not (len(offsets) == len(scores) == len(special)):
        raise ValueError("Token offsets and attribution scores have different lengths.")

    max_abs_score = float(np.max(np.abs(scores))) if len(scores) else 0.0
    parts = []
    cursor = 0

    for (start, end), score, is_special in zip(offsets, scores, special):
        if is_special or end <= start:
            continue

        parts.append(caption[cursor:start])
        magnitude = abs(float(score)) / max_abs_score if max_abs_score else 0.0
        alpha = 0.0 if magnitude == 0 else 0.08 + 0.77 * magnitude
        color = "37,125,224" if score >= 0 else "220,60,61"
        parts.append(html.Span(
            caption[start:end],
            title=f"contribution: {score:+.5f}",
            style={
                "backgroundColor": f"rgba({color}, {alpha:.3f})",
                "borderRadius": "3px",
            },
        ))
        cursor = end

    parts.append(caption[cursor:])

    return html.Div(parts, style={"lineHeight": 2})
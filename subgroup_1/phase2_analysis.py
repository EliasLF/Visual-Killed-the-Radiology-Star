"""
phase2_analysis.py - model-free analysis helpers (numpy / sklearn / scipy only).

  retrieval          recall@k, modality gap
  caption ablation   strip modality / anatomy words, random-word control, re-encode, measure drop
  directions         fit & project out a concept direction (e.g. "modality") from embeddings
  layer-wise probes  linear probe, kNN purity, linear CKA for (N, L, D) feature stacks
  saliency stats     entropy, border/centre mass, overlay mass, background mass per map
  group comparison   Mann-Whitney U + rank-biserial effect size + bootstrap CI
"""
from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# word lists for caption ablation (extend freely)
# --------------------------------------------------------------------------- #
MODALITY_TERMS = [
    r"ct", r"cect", r"hrct", r"computed tomography", r"mri", r"mr", r"magnetic resonance( imaging)?",
    r"t1[- ]?weighted", r"t2[- ]?weighted", r"flair", r"dwi", r"x[- ]?ray", r"radiograph(y|ic)?",
    r"radiogram", r"plain film", r"ultrasound", r"ultrasonograph(y|ic)", r"sonograph(y|ic)", r"us",
    r"doppler", r"pet", r"pet/ct", r"scintigraph(y|ic)", r"angiogra(m|phy)", r"fluoroscop(y|ic)",
    r"mammogra(m|phy)", r"scan",
]
PLANE_TERMS = [r"axial", r"coronal", r"sagittal", r"transverse", r"oblique", r"lateral", r"frontal",
               r"anteroposterior", r"posteroanterior", r"ap", r"pa", r"view", r"section", r"slice", r"image"]
ANATOMY_TERMS = [r"chest", r"thorax", r"thoracic", r"lung[s]?", r"pulmonary", r"cardiac", r"heart", r"brain",
                 r"cerebral", r"head", r"skull", r"neck", r"abdomen", r"abdominal", r"liver", r"hepatic",
                 r"kidney", r"renal", r"pelvis", r"pelvic", r"spine", r"spinal", r"lumbar", r"cervical",
                 r"knee", r"shoulder", r"hip", r"ankle", r"foot", r"hand", r"wrist", r"elbow", r"femur",
                 r"breast", r"thyroid", r"bladder", r"pancrea\w+", r"spleen", r"rib[s]?"]
CITATION_PATTERN = r"\[[^\]]*\]|\bfig(ure)?\.?\s*\d+\w*|\bpatient\s*n[°o]?\s*\d+"


def _pattern(terms: Sequence[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(terms) + r")\b", flags=re.IGNORECASE)


def strip_terms(caption: str, terms: Sequence[str] | str) -> str:
    """Remove every whole-word match of ``terms`` (list of regex fragments, or a ready regex string)."""
    pat = re.compile(terms, re.IGNORECASE) if isinstance(terms, str) else _pattern(terms)
    return re.sub(r"\s{2,}", " ", pat.sub(" ", caption)).strip()


def count_terms(caption: str, terms: Sequence[str]) -> int:
    return len(_pattern(terms).findall(caption))


def drop_random_words(caption: str, n: int, rng: np.random.Generator) -> str:
    """Control for ablation: delete n random words (so 'removed k words' is comparable across categories)."""
    w = caption.split()
    if n <= 0 or len(w) <= n:
        return caption
    drop = set(rng.choice(len(w), size=n, replace=False).tolist())
    return " ".join(x for i, x in enumerate(w) if i not in drop)


def ablation_variants(captions: Sequence[str], seed: int = 0) -> dict[str, list[str]]:
    """
    {name: captions} for: original, no_modality, no_plane, no_anatomy, no_citation, and a
    random-word control that removes as many words as 'no_modality' did (per caption).
    """
    rng = np.random.default_rng(seed)
    nomod = [strip_terms(c, MODALITY_TERMS) for c in captions]
    n_removed = [len(c.split()) - len(m.split()) for c, m in zip(captions, nomod)]
    return {
        "original": list(captions),
        "no_modality": nomod,
        "no_plane": [strip_terms(c, PLANE_TERMS) for c in captions],
        "no_anatomy": [strip_terms(c, ANATOMY_TERMS) for c in captions],
        "no_citation": [strip_terms(c, CITATION_PATTERN) for c in captions],
        "random_control": [drop_random_words(c, k, rng) for c, k in zip(captions, n_removed)],
    }


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #
def paired_similarity(img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    return (np.asarray(img) * np.asarray(txt)).sum(-1)


def recall_at_k(img: np.ndarray, txt: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    """Image->text and text->image recall@k where item i matches item i."""
    S = np.asarray(img) @ np.asarray(txt).T
    out = {}
    diag = np.diag(S)[:, None]
    rank_i2t = (S > diag).sum(1)                 # 0 = best
    rank_t2i = (S.T > diag).sum(1)
    for k in ks:
        out[f"i2t@{k}"] = float((rank_i2t < k).mean())
        out[f"t2i@{k}"] = float((rank_t2i < k).mean())
    out["median_rank_i2t"] = float(np.median(rank_i2t) + 1)
    return out


def modality_gap(img: np.ndarray, txt: np.ndarray) -> dict[str, float]:
    """Centroid distance between normalised image and text embeddings (the CLIP 'modality gap')."""
    ci, ct = img.mean(0), txt.mean(0)
    return {"gap_norm": float(np.linalg.norm(ci - ct)), "image_centroid_norm": float(np.linalg.norm(ci)),
            "text_centroid_norm": float(np.linalg.norm(ct)),
            "cos_centroids": float(ci @ ct / (np.linalg.norm(ci) * np.linalg.norm(ct)))}


# --------------------------------------------------------------------------- #
# concept directions
# --------------------------------------------------------------------------- #
def class_mean_directions(emb: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal basis spanning the class-mean differences (the 'concept subspace'). -> (basis (k,D), classes)"""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    means = np.stack([emb[labels == c].mean(0) for c in classes])
    centred = means - means.mean(0, keepdims=True)
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    k = int((s > 1e-8 * s.max()).sum())
    return vt[:k], classes


def project_out(emb: np.ndarray, basis: np.ndarray, renormalise: bool = True) -> np.ndarray:
    out = emb - (emb @ basis.T) @ basis
    return out / np.linalg.norm(out, axis=-1, keepdims=True) if renormalise else out


# --------------------------------------------------------------------------- #
# layer-wise analysis of (N, L, D) feature stacks
# --------------------------------------------------------------------------- #
def valid_label_mask(labels: np.ndarray, min_count: int) -> np.ndarray:
    labels = np.asarray(labels)
    vals, cnt = np.unique(labels, return_counts=True)
    ok = set(vals[cnt >= min_count].tolist())
    return np.array([l in ok for l in labels])


def layerwise_probe(feats: np.ndarray, labels: Sequence, cv: int = 5, max_dim: int = 128, C: float = 0.5,
                    min_count: int | None = None, shuffle_control: bool = False, seed: int = 0) -> np.ndarray:
    """
    Cross-validated *balanced accuracy* of a linear probe on every layer. -> (L,)
    features are standardised, PCA-reduced to ``max_dim`` (fit inside CV folds via a Pipeline).
    shuffle_control=True permutes the labels => the chance-level reference curve.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = np.asarray(labels)
    keep = valid_label_mask(labels, min_count or cv)
    X, y = feats[keep], labels[keep]
    if shuffle_control:
        y = np.random.default_rng(seed).permutation(y)
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
    scores = []
    for l in range(X.shape[1]):
        Xl = X[:, l]
        pca = PCA(max(1, min(max_dim, Xl.shape[1], int(len(Xl) * (cv - 1) / cv) - 1)), random_state=seed)   # must fit the smaller CV train folds
        clf = make_pipeline(StandardScaler(), pca, LogisticRegression(C=C, max_iter=300))
        pred = cross_val_predict(clf, Xl, y, cv=skf)
        scores.append(balanced_accuracy_score(y, pred))
    return np.array(scores)


def layerwise_knn_purity(feats: np.ndarray, labels: Sequence, k: int = 10) -> np.ndarray:
    """Mean fraction of the k nearest (cosine) neighbours sharing the label, per layer. -> (L,)"""
    from sklearn.neighbors import NearestNeighbors
    labels = np.asarray(labels)
    out = []
    for l in range(feats.shape[1]):
        X = feats[:, l] - feats[:, l].mean(0)
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(X)), metric="cosine").fit(X)
        idx = nn.kneighbors(X, return_distance=False)[:, 1:]
        out.append((labels[idx] == labels[:, None]).mean())
    return np.array(out)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019) between two (N, D) representations of the same N inputs."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro") + 1e-12))


def cka_matrix(feats: np.ndarray, max_n: int = 3000, seed: int = 0) -> np.ndarray:
    """(L, L) CKA between all layer pairs."""
    n = feats.shape[0]
    if n > max_n:
        feats = feats[np.random.default_rng(seed).choice(n, max_n, replace=False)]
    L = feats.shape[1]
    M = np.eye(L)
    for i in range(L):
        for j in range(i + 1, L):
            M[i, j] = M[j, i] = linear_cka(feats[:, i], feats[:, j])
    return M


def lens_retrieval_by_layer(lens_feats: np.ndarray, txt: np.ndarray, ks=(1, 10)) -> dict[str, np.ndarray]:
    """recall@k of image->caption retrieval when every layer is read out through the final head. (L,) per k."""
    res = {f"i2t@{k}": [] for k in ks}
    for l in range(lens_feats.shape[1]):
        r = recall_at_k(lens_feats[:, l], txt, ks)
        for k in ks:
            res[f"i2t@{k}"].append(r[f"i2t@{k}"])
    return {k: np.array(v) for k, v in res.items()}


# --------------------------------------------------------------------------- #
# saliency statistics
# --------------------------------------------------------------------------- #
def saliency_stats(maps: np.ndarray, images: Sequence, ring: int = 2) -> "pd.DataFrame":
    """
    One row per (map, image). ``maps`` (B, g, g) in any positive scale, ``images`` PIL list.
    Columns (all fractions of total saliency mass unless stated):
        entropy        normalised Shannon entropy in [0,1] (1 = perfectly diffuse)
        border_mass    mass in the outer ``ring`` patches
        centre_mass    mass in the central half of the grid (inner 50% x 50%)
        overlay_mass   mass on patches containing saturated colour (arrows, text, annotations)
        dark_bg_mass   mass on near-black background patches
        overlay_lift / dark_bg_lift   mass share divided by area share (1 = proportional to area, >1 = over-weighted)
        peak_on_overlay  1 if the argmax patch is an overlay patch
        gini           concentration: Gini coefficient of the map
    NOTE: ``images`` must be the model's own crop (``insp.view(im)`` / ``saliency_batch(...)['views']``).
    """
    import pandas as pd
    from PIL import Image
    rows = []
    for m, im in zip(maps, images):
        g = m.shape[0]
        w = np.clip(m, 0, None).astype(np.float64)
        w = w / (w.sum() + 1e-12)
        p = w[w > 0]
        ent = float(-(p * np.log(p)).sum() / np.log(g * g))
        yy, xx = np.mgrid[:g, :g]
        border = ((yy < ring) | (yy >= g - ring) | (xx < ring) | (xx >= g - ring))
        lo, hi = g // 4, g - g // 4
        centre = (yy >= lo) & (yy < hi) & (xx >= lo) & (xx < hi)
        a = np.asarray(im.convert("RGB").resize((g * 8, g * 8), Image.BILINEAR)).astype(np.float32)
        sat = a.max(-1) - a.min(-1)
        lum = a.mean(-1)
        overlay = (sat > 60).astype(float).reshape(g, 8, g, 8).mean(axis=(1, 3)) > 0.05
        dark = lum.reshape(g, 8, g, 8).mean(axis=(1, 3)) < 25
        srt = np.sort(w.ravel())
        n = srt.size
        gini = float((2 * np.arange(1, n + 1) - n - 1).dot(srt) / (n * srt.sum() + 1e-12))
        ov_m, dk_m = w[overlay].sum(), w[dark].sum()
        rows.append(dict(entropy=ent, border_mass=w[border].sum(), centre_mass=w[centre].sum(),
                         overlay_mass=ov_m, overlay_area=overlay.mean(),
                         overlay_lift=ov_m / overlay.mean() if overlay.any() else np.nan,   # >1: more mass than area share
                         dark_bg_mass=dk_m, dark_bg_area=dark.mean(),
                         dark_bg_lift=dk_m / dark.mean() if dark.any() else np.nan,
                         peak_on_overlay=float(overlay.flat[int(np.argmax(w))]), gini=gini))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# group statistics
# --------------------------------------------------------------------------- #
def compare_groups(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """
    Mann-Whitney U test, rank-biserial effect size (r = 2U/(n1 n2) - 1, in [-1, 1]; >0: a tends larger)
    and a bootstrap 95% CI for the difference of medians.
    """
    from scipy.stats import mannwhitneyu
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    U, p = mannwhitneyu(a, b, alternative="two-sided")
    rng = np.random.default_rng(seed)
    diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n_boot)]
    return {"n_a": len(a), "n_b": len(b), "median_a": float(np.median(a)), "median_b": float(np.median(b)),
            "diff_median": float(np.median(a) - np.median(b)),
            "ci_lo": float(np.percentile(diffs, 2.5)), "ci_hi": float(np.percentile(diffs, 97.5)),
            "rank_biserial": float(2 * U / (len(a) * len(b)) - 1), "p_value": float(p)}


def compare_table(stats_by_group: Mapping[str, "pd.DataFrame"], reference: str, columns: Sequence[str]) -> "pd.DataFrame":
    """Compare every group against ``reference`` on each saliency statistic."""
    import pandas as pd
    rows = []
    for g, df in stats_by_group.items():
        if g == reference:
            continue
        for c in columns:
            rows.append({"group": g, "vs": reference, "stat": c,
                         **compare_groups(df[c].values, stats_by_group[reference][c].values)})
    return pd.DataFrame(rows)


def auc_deletion(curve: np.ndarray) -> float:
    """Normalised area under a deletion curve (score vs fraction deleted)."""
    c = np.asarray(curve, float)
    return float(np.trapezoid(c, dx=1.0 / (len(c) - 1)))


# --------------------------------------------------------------------------- #
# token-level aggregation
# --------------------------------------------------------------------------- #
def words_from_pieces(tokens: Sequence[str], scores: Sequence[float], special: Sequence[bool]):
    """Merge BERT word-pieces ('##xx') back into words, summing their scores. Special tokens dropped."""
    words, vals = [], []
    for t, v, sp in zip(tokens, scores, special):
        if sp:
            continue
        if t.startswith("##") and words:
            words[-1] += t[2:]
            vals[-1] += float(v)
        else:
            words.append(t)
            vals.append(float(v))
    return words, np.array(vals)


def token_category_mass(result: Mapping, categories: Mapping[str, Sequence[str]]) -> dict[str, dict[str, float]]:
    """
    For one ``token_attribution`` result: for each category (name -> list of regex words) return
        {'mass_share':  share of the total |attribution| carried by words of that category,
         'word_share':  share of the words that belong to the category}
    If mass_share >> word_share the model leans on that category more than its frequency would suggest.
    """
    words, vals = words_from_pieces(result["tokens"], result["scores"], result["special"])
    tot = np.abs(vals).sum() + 1e-12
    out = {}
    for name, terms in categories.items():
        pat = re.compile(r"^(?:" + "|".join(terms) + r")$", re.IGNORECASE)
        m = np.array([bool(pat.match(w.strip(".,;:()"))) for w in words])
        out[name] = {"mass_share": float(np.abs(vals[m]).sum() / tot) if m.any() else 0.0,
                     "word_share": float(m.mean()) if len(m) else 0.0,
                     "n_words": int(m.sum())}
    return out

"""
phase2_hooks.py - model-facing code for BiomedCLIP interpretability.

Everything that touches model internals lives here:

  * per-layer features of the image tower (CLS / mean token / "logit lens")
  * per-layer features of the text tower
  * attention capture (all layers, all heads) + attention summaries
  * saliency for the image tower, all w.r.t. a *target text embedding*
        - attention rollout          (Abnar & Zuidema 2020, target independent)
        - Grad-CAM on a block output (Selvaraju 2017, ViT flavour)
        - gradient-weighted attention relevance (Chefer et al. 2021)
        - occlusion                  (model agnostic reference)
  * token attribution for the text tower (occlusion / grad x input / integrated gradients)
  * sanity checks (cascading weight randomisation)

BiomedCLIP layout (open_clip):
    model.visual         -> TimmModel
    model.visual.trunk   -> timm VisionTransformer (ViT-B/16, 12 blocks, CLS pooling)
    model.visual.head    -> Linear(768 -> 512)
    model.text           -> HFTextEncoder (PubMedBERT + CLS pooler + MLP proj)

Typical use
-----------
    insp = BiomedClipInspector(model, tokenizer, preprocess)
    feats = insp.layer_features(pil_images)                    # dict of (N, L+1, D) arrays
    t = insp.encode_text(["chest"])                            # (1, 512), normalised
    maps = insp.saliency(x, t.expand(len(x), -1), method="chefer")   # (B, 14, 14)
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SALIENCY_METHODS = ("rollout", "gradcam", "chefer", "occlusion")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _minmax(m: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Min-max normalise every map in a (B, h, w) array to [0, 1]."""
    m = np.asarray(m, dtype=np.float64)
    lo = m.reshape(len(m), -1).min(1)[:, None, None]
    hi = m.reshape(len(m), -1).max(1)[:, None, None]
    return (m - lo) / (hi - lo + eps)


def upsample_map(m: np.ndarray, size: tuple[int, int], mode: str = "bilinear") -> np.ndarray:
    """(B, g, g) or (g, g) patch-grid map -> (B, H, W) or (H, W) pixel map."""
    single = m.ndim == 2
    t = torch.as_tensor(m, dtype=torch.float32)
    t = t[None, None] if single else t[:, None]
    t = F.interpolate(t, size=size, mode=mode, align_corners=False if mode != "nearest" else None)
    t = t[0, 0] if single else t[:, 0]
    return t.numpy()


@dataclass
class _Capture:
    """Everything recorded during one forward pass (see BiomedClipInspector.capture)."""
    tokens: list = field(default_factory=list)   # [0]=after patch-embed(+pos), [i]=output of block i-1; (B, T, D)
    attn: list = field(default_factory=list)     # per block, (B, H, T, T), post-softmax


# --------------------------------------------------------------------------- #
# main class
# --------------------------------------------------------------------------- #
class BiomedClipInspector:
    def __init__(self, model, tokenizer, preprocess, device: torch.device | str = "cpu", context_length: int | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        self.device = device
        # BiomedCLIP was trained with 256 tokens; never exceed what the BERT position table supports
        max_pos = int(getattr(model.text.config, "max_position_embeddings", 256))
        self.context_length = min(context_length or 256, max_pos)
        self.model.to(device)
        for p in self.model.parameters():          # we only ever need grads w.r.t. activations / inputs
            p.requires_grad_(False)

        self.visual = model.visual
        self.trunk = model.visual.trunk
        if not (hasattr(self.trunk, "blocks") and hasattr(self.trunk, "patch_embed")):
            raise TypeError("Expected a timm VisionTransformer trunk (BiomedCLIP). "
                            "Other image towers need their own hooks.")
        self.blocks = self.trunk.blocks
        self.n_layers = len(self.blocks)
        self.n_heads = self.blocks[0].attn.num_heads
        self.grid = tuple(self.trunk.patch_embed.grid_size)        # (14, 14) for ViT-B/16 @224
        self.n_prefix = int(getattr(self.trunk, "num_prefix_tokens", 1))
        self.text = model.text
        self.text_model = model.text.transformer                   # HF BertModel

    # ------------------------------------------------------------------ #
    # preprocessing / basic encoders
    # ------------------------------------------------------------------ #
    def prep(self, images: Sequence) -> torch.Tensor:
        """PIL images -> (B, 3, H, W) tensor on device."""
        return torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)

    def view(self, im):
        """
        The image *as the model sees it* (resize + centre-crop only, no normalisation), as PIL.
        Saliency maps live on this crop, so always overlay / compute statistics on ``view(im)``,
        not on the raw dataset image.
        """
        im = im.convert("RGB")
        for t in getattr(self.preprocess, "transforms", []):
            if any(k in type(t).__name__ for k in ("Resize", "Crop")):
                im = t(im)
        return im

    @torch.no_grad()
    def encode_images(self, images: Sequence, batch_size: int = 32, progress: bool = True) -> torch.Tensor:
        out = []
        for x in self._batches(images, batch_size, "encode images", progress):
            out.append(self.model.encode_image(self.prep(x), normalize=True).cpu())
        return torch.cat(out)

    def tokenize(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.tokenizer(list(texts), context_length=self.context_length).to(self.device)
        pad = self.text.config.pad_token_id
        mask = (ids != pad).long() if pad is not None else torch.ones_like(ids)
        return ids, mask

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], batch_size: int = 64, progress: bool = False) -> torch.Tensor:
        out = []
        for t in self._batches(list(texts), batch_size, "encode text", progress):
            out.append(self.model.encode_text(self.tokenizer(t, context_length=self.context_length).to(self.device),
                                              normalize=True).cpu())
        return torch.cat(out)

    @staticmethod
    def _batches(items, bs, desc, progress):
        rng = range(0, len(items), bs)
        if progress:
            try:
                from tqdm.auto import tqdm
                rng = tqdm(rng, desc=desc)
            except Exception:
                pass
        for i in rng:
            yield items[i:i + bs]

    # ------------------------------------------------------------------ #
    # hook context manager
    # ------------------------------------------------------------------ #
    @contextlib.contextmanager
    def capture(self, attn: bool = False, retain_grad: bool = False):
        """
        Record token activations after the embedding and after every block, and optionally the
        softmax attention of every block. With ``retain_grad`` the tensors keep ``.grad`` after
        ``backward()`` (needed for Grad-CAM / Chefer).

        Attention weights are exposed by temporarily switching timm's fused SDPA off and hooking the
        attention-dropout module that sits right behind the softmax. Original state is restored on exit.
        """
        cap = _Capture()
        handles, fused_state = [], []

        def keep(t):
            if retain_grad and t.requires_grad:
                t.retain_grad()
            return t

        # layer 0: after patch embedding + position embedding (+ norm_pre)
        handles.append(self.trunk.norm_pre.register_forward_hook(lambda m, i, o: cap.tokens.append(keep(o))))
        for blk in self.blocks:
            handles.append(blk.register_forward_hook(lambda m, i, o: cap.tokens.append(keep(o))))
            if attn:
                fused_state.append((blk.attn, blk.attn.fused_attn))
                blk.attn.fused_attn = False
                handles.append(blk.attn.attn_drop.register_forward_hook(
                    lambda m, i, o: cap.attn.append(keep(o))))
        try:
            yield cap
        finally:
            for h in handles:
                h.remove()
            for mod, state in fused_state:
                mod.fused_attn = state

    # ------------------------------------------------------------------ #
    # projecting intermediate tokens through the head ("logit lens")
    # ------------------------------------------------------------------ #
    def lens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Push any layer's token sequence (B, T, D) through the final norm, pooling and projection
        -> normalised 512-d embedding living in the joint image-text space.
        """
        h = self.trunk.forward_head(self.trunk.norm(tokens))
        return F.normalize(self.visual.head(h), dim=-1)

    # ------------------------------------------------------------------ #
    # 1. per-layer image features
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def layer_features(self, images: Sequence, batch_size: int = 32, progress: bool = True,
                       keep_patch_tokens: bool = False) -> dict[str, np.ndarray]:
        """
        Returns dict of float32 arrays, with L+1 = n_layers + 1 'layers' (index 0 = embedding):
            cls   (N, L+1, D)  CLS token of each layer
            mean  (N, L+1, D)  mean of the patch tokens of each layer
            lens  (N, L+1, E)  each layer's tokens through final norm+head (E=512, normalised)
        With keep_patch_tokens=True also 'patch_last' (N, g*g, D) of the final block (memory heavy).
        """
        cls_l, mean_l, lens_l, patch_l = [], [], [], []
        for x in self._batches(images, batch_size, "layer features", progress):
            xb = self.prep(x)
            with self.capture() as cap:
                self.model.encode_image(xb, normalize=True)
            toks = torch.stack(cap.tokens, 1)                       # (B, L+1, T, D)
            cls_l.append(toks[:, :, 0].cpu())
            mean_l.append(toks[:, :, self.n_prefix:].mean(2).cpu())
            lens_l.append(torch.stack([self.lens(t) for t in cap.tokens], 1).cpu())
            if keep_patch_tokens:
                patch_l.append(toks[:, -1, self.n_prefix:].cpu())
        out = {"cls": torch.cat(cls_l).numpy(), "mean": torch.cat(mean_l).numpy(),
               "lens": torch.cat(lens_l).numpy()}
        if keep_patch_tokens:
            out["patch_last"] = torch.cat(patch_l).numpy()
        return out

    # ------------------------------------------------------------------ #
    # 2. per-layer text features
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def text_layer_features(self, texts: Sequence[str], batch_size: int = 64, progress: bool = True) -> dict:
        """CLS and masked-mean token of every BERT layer -> arrays (N, L+1, D)."""
        cls_l, mean_l = [], []
        for t in self._batches(list(texts), batch_size, "text layer features", progress):
            ids, mask = self.tokenize(t)
            hs = self.text_model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            hs = torch.stack(hs, 1)                                  # (B, L+1, T, D)
            m = mask[:, None, :, None].float()
            cls_l.append(hs[:, :, 0].cpu())
            mean_l.append(((hs * m).sum(2) / m.sum(2)).cpu())
        return {"cls": torch.cat(cls_l).numpy(), "mean": torch.cat(mean_l).numpy()}

    # ------------------------------------------------------------------ #
    # 3. attention summaries
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def attention_summary(self, images: Sequence, batch_size: int = 8, progress: bool = True) -> dict:
        """
        Per layer & head statistics averaged over images:
            cls_entropy   (L, H)  entropy (nats) of the CLS -> all-tokens attention
            cls_to_patch  (L, H)  share of CLS attention that goes to patch tokens (rest: CLS itself)
            mean_dist     (L, H)  attention-weighted mean distance in patch units between patch tokens
        """
        gh, gw = self.grid
        yy, xx = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
        pos = torch.stack([yy.flatten(), xx.flatten()], 1).float()
        dist = torch.cdist(pos, pos).to(self.device)                 # (P, P)
        ent, share, mdist, n = 0, 0, 0, 0
        for x in self._batches(images, batch_size, "attention summary", progress):
            with self.capture(attn=True) as cap:
                self.model.encode_image(self.prep(x), normalize=True)
            A = torch.stack(cap.attn, 1)                             # (B, L, H, T, T)
            c = A[:, :, :, 0]                                        # (B, L, H, T)
            ent = ent + (-(c * (c + 1e-12).log()).sum(-1)).sum(0).cpu()
            share = share + c[..., self.n_prefix:].sum(-1).sum(0).cpu()
            P = A[..., self.n_prefix:, self.n_prefix:]
            P = P / P.sum(-1, keepdim=True).clamp_min(1e-12)
            mdist = mdist + (P * dist).sum(-1).mean(-1).sum(0).cpu()
            n += A.shape[0]
        return {"cls_entropy": (ent / n).numpy(), "cls_to_patch": (share / n).numpy(),
                "mean_dist": (mdist / n).numpy()}

    # ------------------------------------------------------------------ #
    # 4. image saliency
    # ------------------------------------------------------------------ #
    def _score(self, x: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """Per-image cosine similarity to its target text embedding -> (B,)."""
        img = self.model.encode_image(x, normalize=True)
        return (img * text_emb.to(x.device)).sum(-1)

    def saliency(self, x: torch.Tensor, text_emb: torch.Tensor, method: str = "chefer", **kw) -> np.ndarray:
        """
        x: (B,3,H,W) preprocessed images, text_emb: (B,E) (or (E,)) normalised targets.
        Returns (B, gh, gw) maps in [0,1] (per-map min-max).
        """
        if text_emb.ndim == 1:
            text_emb = text_emb[None].expand(len(x), -1)
        fn = {"rollout": self._rollout, "gradcam": self._gradcam,
              "chefer": self._chefer, "occlusion": self._occlusion}[method]
        return _minmax(fn(x, text_emb, **kw))

    def saliency_batch(self, images: Sequence, text_emb: torch.Tensor, methods: Iterable[str] = ("rollout", "gradcam", "chefer"),
                       batch_size: int = 8, progress: bool = True, method_kwargs: dict | None = None) -> dict:
        """
        Saliency for a list of PIL images (one target text embedding per image, or one shared (E,) target).
        Returns {'views': [PIL 224 crops], 'maps': {method: (N, g, g)}}.
        """
        methods = list(methods)
        method_kwargs = method_kwargs or {}
        if text_emb.ndim == 1:
            text_emb = text_emb[None].expand(len(images), -1)
        maps = {m: [] for m in methods}
        for i in range(0, len(images), batch_size):
            x = self.prep(images[i:i + batch_size])
            te = text_emb[i:i + batch_size].to(self.device)
            for m in methods:
                maps[m].append(self.saliency(x, te, m, **method_kwargs.get(m, {})))
            if progress:
                print(f"\rsaliency {min(i + batch_size, len(images))}/{len(images)}", end="")
        if progress:
            print()
        return {"views": [self.view(im) for im in images], "maps": {m: np.concatenate(v) for m, v in maps.items()}}

    def saliency_all(self, x, text_emb, methods: Iterable[str] = SALIENCY_METHODS, **kw) -> dict[str, np.ndarray]:
        return {m: self.saliency(x, text_emb, m, **kw.get(m, {})) for m in methods}

    # -- attention rollout ------------------------------------------------ #
    @torch.no_grad()
    def _rollout(self, x, text_emb=None, head_fusion: str = "mean", discard_ratio: float = 0.0,
                 start_layer: int = 0):
        with self.capture(attn=True) as cap:
            self.model.encode_image(x, normalize=True)
        T = cap.attn[0].shape[-1]
        R = torch.eye(T, device=x.device)[None].expand(len(x), -1, -1).clone()
        for A in cap.attn[start_layer:]:
            A = {"mean": A.mean(1), "max": A.amax(1), "min": A.amin(1)}[head_fusion]   # (B, T, T)
            if discard_ratio > 0:
                flat = A.flatten(1)
                k = int(flat.shape[1] * discard_ratio)
                thr = flat.kthvalue(max(k, 1), dim=1).values[:, None, None]
                A = torch.where(A < thr, torch.zeros_like(A), A)
            A = 0.5 * A + 0.5 * torch.eye(T, device=A.device)                          # residual connection
            A = A / A.sum(-1, keepdim=True)
            R = A @ R
        return R[:, 0, self.n_prefix:].reshape(len(x), *self.grid).cpu().numpy()

    # -- Grad-CAM ---------------------------------------------------------- #
    def _gradcam(self, x, text_emb, layer: int = -2):
        """
        Grad-CAM on the output of block ``layer`` (negative = from the end).

        NOTE: with CLS pooling the *last* block's patch tokens have exactly zero gradient (only its
        CLS token reaches the head), so the default is the second-to-last block. A warning is
        raised if the chosen layer yields an all-zero map.
        """
        idx = layer if layer >= 0 else self.n_layers + layer      # block index
        x = x.clone().requires_grad_(True)
        with torch.enable_grad(), self.capture(retain_grad=True) as cap:
            score = self._score(x, text_emb)
            score.sum().backward()
        tok = cap.tokens[idx + 1]                                  # +1: slot 0 is the embedding
        g, a = tok.grad[:, self.n_prefix:], tok[:, self.n_prefix:].detach()
        w = g.mean(1, keepdim=True)                                # (B,1,D) channel weights
        cam = F.relu((w * a).sum(-1))                              # (B, P)
        if float(cam.abs().sum()) == 0:
            import warnings
            warnings.warn(f"Grad-CAM map for block {idx} is all zero - pick an earlier layer.")
        return cam.reshape(len(x), *self.grid).detach().cpu().numpy()

    # -- Chefer et al. gradient-weighted attention relevance ---------------- #
    def _chefer(self, x, text_emb, start_layer: int = 0):
        x = x.clone().requires_grad_(True)
        with torch.enable_grad(), self.capture(attn=True, retain_grad=True) as cap:
            score = self._score(x, text_emb)
            score.sum().backward()
        T = cap.attn[0].shape[-1]
        R = torch.eye(T, device=x.device)[None].expand(len(x), -1, -1).clone()
        for A in cap.attn[start_layer:]:
            g = A.grad if A.grad is not None else torch.zeros_like(A)
            Abar = (g * A).clamp(min=0).mean(1).detach()           # positive grad-weighted, head mean
            R = R + Abar @ R
        return R[:, 0, self.n_prefix:].reshape(len(x), *self.grid).detach().cpu().numpy()

    # -- occlusion ---------------------------------------------------------- #
    @torch.no_grad()
    def _occlusion(self, x, text_emb, window: int = 2, stride: int = 1, batch_size: int = 64):
        """Slide a (window x window)-patch grey square over the grid; saliency = score drop."""
        gh, gw = self.grid
        ph, pw = x.shape[-2] // gh, x.shape[-1] // gw
        maps = []
        for i in range(len(x)):
            base = self._score(x[i:i + 1], text_emb[i:i + 1]).item()
            rs, cs = list(range(0, gh - window + 1, stride)), list(range(0, gw - window + 1, stride))
            if rs[-1] != gh - window: rs.append(gh - window)          # make sure the last rows/cols are covered
            if cs[-1] != gw - window: cs.append(gw - window)
            pos = [(r, c) for r in rs for c in cs]
            acc, cnt = np.zeros((gh, gw)), np.zeros((gh, gw))
            for j in range(0, len(pos), batch_size):
                chunk = pos[j:j + batch_size]
                xb = x[i:i + 1].repeat(len(chunk), 1, 1, 1)
                for k, (r, c) in enumerate(chunk):
                    xb[k, :, r * ph:(r + window) * ph, c * pw:(c + window) * pw] = 0.0   # 0 = dataset mean after norm
                drop = base - self._score(xb, text_emb[i:i + 1].expand(len(chunk), -1)).cpu().numpy()
                for k, (r, c) in enumerate(chunk):
                    acc[r:r + window, c:c + window] += drop[k]
                    cnt[r:r + window, c:c + window] += 1
            maps.append(acc / np.maximum(cnt, 1))
        return np.stack(maps)

    # ------------------------------------------------------------------ #
    # 5. sanity check: cascading randomisation (Adebayo et al. 2018)
    # ------------------------------------------------------------------ #
    def cascading_randomization(self, x: torch.Tensor, text_emb: torch.Tensor, method: str,
                                n_steps: int = 4, seed: int = 0, **kw) -> dict:
        """
        Re-initialise the image tower block by block from the top down and recompute the map.
        A trustworthy method must change (low rank correlation with the original) once weights are random.
        Returns {'randomized_blocks': [...], 'spearman': (n_steps+1, B)}  (first row = identity = 1.0).
        """
        from scipy.stats import spearmanr
        if text_emb.ndim == 1:
            text_emb = text_emb[None].expand(len(x), -1)
        base = self.saliency(x, text_emb, method, **kw)
        clone = copy.deepcopy(self.model)
        for p in clone.parameters():
            p.requires_grad_(False)
        other = BiomedClipInspector(clone, self.tokenizer, self.preprocess, self.device, self.context_length)
        g = torch.Generator().manual_seed(seed)
        stops = sorted(set(np.linspace(0, self.n_layers, n_steps + 1).round().astype(int)))
        rows, done = [], 0
        for stop in stops:
            while done < stop:                                       # top-down: last block first
                blk = other.blocks[self.n_layers - 1 - done]
                for p in blk.parameters():
                    p.data = (torch.randn(p.shape, generator=g) * 0.02).to(p.dtype)
                done += 1
            m = other.saliency(x, text_emb, method, **kw)
            rows.append([spearmanr(b.ravel(), r.ravel())[0] for b, r in zip(base, m)])
        return {"randomized_blocks": stops, "spearman": np.array(rows)}

    # ------------------------------------------------------------------ #
    # 6. text token attribution
    # ------------------------------------------------------------------ #
    def _text_from_embeds(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.text_model(inputs_embeds=embeds, attention_mask=mask)
        return F.normalize(self.text.proj(self.text.pooler(out, mask)), dim=-1)

    def token_attribution(self, caption: str, image_emb: torch.Tensor, method: str = "ig",
                          n_steps: int = 24) -> dict:
        """
        Attribute the image-text cosine similarity to the caption's word-pieces.
            method='occlusion' : replace one token with [MASK], score drop (positive = token helps)
            method='gxi'       : gradient x input on the word embeddings (summed over hidden dim)
            method='ig'        : integrated gradients, baseline = [PAD] embedding at each position
        Returns {'tokens', 'scores', 'special' (bool mask for [CLS]/[SEP]), 'score'}.
        """
        ids, mask = self.tokenize([caption])
        n = int(mask.sum())
        ids, mask = ids[:, :n], mask[:, :n]                                # drop padding for speed
        tok_str = self.tokenizer.tokenizer.convert_ids_to_tokens(ids[0].tolist())
        sp = set(self.tokenizer.tokenizer.all_special_ids)
        special = np.array([int(i) in sp for i in ids[0]])
        image_emb = F.normalize(image_emb.reshape(1, -1).to(self.device), dim=-1)
        emb_layer = self.text_model.get_input_embeddings()

        def score_fn(e):
            return (self._text_from_embeds(e, mask) * image_emb).sum(-1)

        with torch.no_grad():
            e0 = emb_layer(ids)
            full = score_fn(e0).item()

        if method == "occlusion":
            mask_id = self.tokenizer.tokenizer.mask_token_id
            scores = np.zeros(n)
            with torch.no_grad():
                batch = ids.repeat(n, 1)
                for i in range(n):
                    batch[i, i] = mask_id
                s = self._text_from_embeds(emb_layer(batch), mask.repeat(n, 1))
                scores = full - (s * image_emb).sum(-1).cpu().numpy()
        elif method == "gxi":
            e = e0.clone().requires_grad_(True)
            with torch.enable_grad():
                score_fn(e).sum().backward()
            scores = (e.grad * e).sum(-1)[0].detach().cpu().numpy()
        elif method == "ig":
            pad = self.text.config.pad_token_id or 0
            base = emb_layer(torch.full_like(ids, pad)).detach()
            keep = torch.tensor(special, device=ids.device)[None, :, None]      # keep [CLS]/[SEP] fixed
            base = torch.where(keep, e0, base)
            total = torch.zeros_like(e0)
            for a in (torch.arange(n_steps, device=ids.device).float() + 0.5) / n_steps:
                e = (base + a * (e0 - base)).requires_grad_(True)
                with torch.enable_grad():
                    score_fn(e).sum().backward()
                total += e.grad
            scores = (((e0 - base) * total / n_steps).sum(-1))[0].detach().cpu().numpy()
        else:
            raise ValueError(method)
        return {"tokens": tok_str, "scores": np.asarray(scores), "special": special, "score": full}

    # ------------------------------------------------------------------ #
    # 7. faithfulness: deletion curve
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def deletion_curve(self, x: torch.Tensor, text_emb: torch.Tensor, sal: np.ndarray,
                       n_points: int = 15, order: str = "most_first", seed: int = 0) -> np.ndarray:
        """
        Progressively grey-out patches ranked by ``sal`` (g,g) and track the score of ONE image.
        A faithful map makes the score fall fast with order='most_first' (low AUC).
        Returns (n_points+1,) scores, first = intact image.
        """
        gh, gw = self.grid
        ph, pw = x.shape[-2] // gh, x.shape[-1] // gw
        flat = sal.ravel()
        if order == "random":
            idx = np.random.default_rng(seed).permutation(flat.size)
        else:
            idx = np.argsort(-flat if order == "most_first" else flat)
        ks = np.linspace(0, flat.size, n_points + 1).round().astype(int)
        xs = []
        for k in ks:
            xi = x[:1].clone()
            for j in idx[:k]:
                r, c = divmod(int(j), gw)
                xi[:, :, r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = 0.0
            xs.append(xi)
        s = self._score(torch.cat(xs), text_emb.reshape(1, -1).expand(len(xs), -1))
        return s.cpu().numpy()

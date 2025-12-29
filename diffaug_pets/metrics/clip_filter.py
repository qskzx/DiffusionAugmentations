from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import imagehash
from transformers import CLIPTokenizer, CLIPImageProcessor, CLIPModel

from ..utils.seed import autocast_ctx


# -------------------------
# Basic image sanity checks
# -------------------------

def is_bad_image(pil: Image.Image, min_std: float) -> bool:
    arr = np.array(pil.convert("RGB"), dtype=np.float32)
    if arr.mean() < 5:
        return True
    if arr.std() < float(min_std):
        return True
    return False


def phash_str(pil: Image.Image) -> str:
    return str(imagehash.phash(pil))


# -------------------------
# CLIP
# -------------------------

@torch.no_grad()
def load_clip(model_name: str, device: str):
    tok = CLIPTokenizer.from_pretrained(model_name, use_fast=False)
    imgp = CLIPImageProcessor.from_pretrained(model_name, use_fast=False)
    model = CLIPModel.from_pretrained(
        model_name,
        torch_dtype=(torch.float16 if device == "cuda" else torch.float32),
        use_safetensors=True,
    ).to(device)
    model.eval()
    return tok, imgp, model


def clip_text_for_class(class_idx: int, class_names: List[str], species_token_fn) -> str:
    # Keep this short and stable: CLIP likes simple captions
    cls = class_names[int(class_idx)].replace("_", " ")
    sp = species_token_fn(class_names[int(class_idx)])
    return f"a photo of a single {cls} {sp}"


@torch.no_grad()
def compute_clip_margin_scores(
    df: pd.DataFrame,
    device: str,
    clip_tok,
    clip_imgp,
    clip_model,
    class_names: List[str],
    conf_map: Dict[int, List[int]],
    species_token_fn,
    batch_size: int = 16,
    return_img_emb: bool = False,
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """
    Returns: (df_with_scores, img_emb_matrix or None)
    img_emb_matrix is [N, D] (float32, L2-normalized) aligned with df rows order.
    """
    if df.empty:
        return df, None

    needed_cls = set(df["y"].tolist())
    needed_conf = set()
    for y in needed_cls:
        for j in conf_map.get(int(y), []):
            needed_conf.add(int(j))

    all_text_classes = sorted(list(needed_cls | needed_conf))
    text_list = [clip_text_for_class(i, class_names, species_token_fn) for i in all_text_classes]

    text_inputs = clip_tok(text_list, padding=True, truncation=True, return_tensors="pt")
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

    with autocast_ctx(device):
        te = clip_model.get_text_features(**text_inputs)
    te = te / te.norm(dim=-1, keepdim=True)

    cls2pos = {c: i for i, c in enumerate(all_text_classes)}

    clip_own: List[float] = []
    clip_compmax: List[float] = []
    img_embs: List[np.ndarray] = []

    paths = df["path"].tolist()
    ys = df["y"].tolist()

    for i in range(0, len(paths), int(batch_size)):
        p_batch = paths[i : i + int(batch_size)]
        y_batch = ys[i : i + int(batch_size)]

        imgs = []
        for p in p_batch:
            try:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB").copy())
            except Exception:
                # placeholder black image; will get bad CLIP score anyway
                imgs.append(Image.new("RGB", (224, 224), (0, 0, 0)))

        img_inputs = clip_imgp(images=imgs, return_tensors="pt")
        img_inputs = {k: v.to(device) for k, v in img_inputs.items()}

        with autocast_ctx(device):
            ie = clip_model.get_image_features(**img_inputs)
        ie = ie / ie.norm(dim=-1, keepdim=True)

        # own class similarity
        own_pos = torch.tensor([cls2pos[int(y)] for y in y_batch], device=device)
        te_own = te[own_pos]
        s_own = (ie * te_own).sum(dim=-1)

        # competitor max similarity (confusables)
        s_cmp = []
        for b, y in enumerate(y_batch):
            confs = conf_map.get(int(y), [])
            if not confs:
                s_cmp.append(torch.tensor(0.0, device=device))
                continue
            conf_pos = torch.tensor([cls2pos[int(j)] for j in confs if int(j) in cls2pos], device=device)
            te_conf = te[conf_pos]  # [M, D]
            sims = (te_conf @ ie[b].unsqueeze(-1)).squeeze(-1)  # [M]
            s_cmp.append(sims.max())
        s_cmp = torch.stack(s_cmp, dim=0)

        clip_own.extend(s_own.detach().float().cpu().numpy().tolist())
        clip_compmax.extend(s_cmp.detach().float().cpu().numpy().tolist())

        if return_img_emb:
            img_embs.append(ie.detach().float().cpu().numpy())

    out = df.copy()
    out["clip_own"] = clip_own
    out["clip_compmax"] = clip_compmax
    out["clip_margin"] = out["clip_own"] - out["clip_compmax"]

    if return_img_emb:
        emb = np.concatenate(img_embs, axis=0) if img_embs else None
        return out, emb
    return out, None


# -------------------------
# Baseline label-consistency
# -------------------------

@torch.no_grad()
def compute_baseline_scores(
    df: pd.DataFrame,
    device: str,
    baseline_model: nn.Module,
    baseline_tf,
    batch_size: int = 64,
) -> pd.DataFrame:
    """
    Adds:
      - base_pred (int)
      - base_ptrue (float): P(y_true | baseline)
      - base_pmax (float): max prob
    """
    if df.empty:
        return df

    baseline_model.eval()
    baseline_model.to(device)

    paths = df["path"].tolist()
    ys = df["y"].tolist()

    base_pred: List[int] = []
    base_ptrue: List[float] = []
    base_pmax: List[float] = []

    for i in range(0, len(paths), int(batch_size)):
        p_batch = paths[i : i + int(batch_size)]
        y_batch = ys[i : i + int(batch_size)]

        imgs = []
        for p in p_batch:
            try:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB").copy())
            except Exception:
                imgs.append(Image.new("RGB", (224, 224), (0, 0, 0)))

        # baseline_tf must be deterministic (use val_tf, NOT train_tf)
        xb = torch.stack([baseline_tf(im) for im in imgs], dim=0).to(device, non_blocking=True)
        yb = torch.tensor([int(y) for y in y_batch], device=device)

        with autocast_ctx(device):
            logits = baseline_model(xb)

        probs = torch.softmax(logits.float(), dim=-1)
        pred = probs.argmax(dim=-1)
        pmax = probs.max(dim=-1).values
        ptrue = probs.gather(1, yb.view(-1, 1)).squeeze(1)

        base_pred.extend(pred.detach().cpu().numpy().astype(int).tolist())
        base_pmax.extend(pmax.detach().cpu().numpy().astype(float).tolist())
        base_ptrue.extend(ptrue.detach().cpu().numpy().astype(float).tolist())

    out = df.copy()
    out["base_pred"] = base_pred
    out["base_ptrue"] = base_ptrue
    out["base_pmax"] = base_pmax
    return out


# -------------------------
# pHash dedup
# -------------------------

def dedup_phash_group(g: pd.DataFrame, phash_hamming_thr: int) -> pd.DataFrame:
    # DO NOT reset index -> keep original row indices
    g = g.sort_values(["clip_margin", "clip_own"], ascending=False)
    kept_idx = []
    seen = []
    for idx, row in g.iterrows():
        h = imagehash.hex_to_hash(row["phash"])
        ok = True
        for hs in seen:
            if h - hs <= int(phash_hamming_thr):
                ok = False
                break
        if ok:
            kept_idx.append(idx)
            seen.append(h)
    return g.loc[kept_idx]



# -------------------------
# Diversity (CLIP image embeddings)
# -------------------------

def _farthest_point_subset(emb: np.ndarray, scores: np.ndarray, k: int) -> List[int]:
    """
    emb: [N, D] normalized
    scores: [N] used to pick the first seed (best score)
    returns indices (length <= k)
    """
    n = int(emb.shape[0])
    if n == 0:
        return []
    k = min(int(k), n)
    # start from best score
    first = int(np.argmax(scores))
    selected = [first]

    # track min distance to selected (cosine distance since embeddings normalized)
    # cosine dist = 1 - dot
    dots = emb @ emb[first:first+1].T  # [N,1]
    min_dist = 1.0 - dots[:, 0]

    for _ in range(1, k):
        # exclude already selected
        min_dist[selected] = -1.0
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        dots = emb @ emb[nxt:nxt+1].T
        dist = 1.0 - dots[:, 0]
        min_dist = np.minimum(min_dist, dist)

    return selected


# -------------------------
# Config + main entry
# -------------------------

@dataclass
class FilterCfg:
    min_std: float
    phash_hamming_thr: int
    clip_margin_thr: float
    clip_own_min: float
    keep_per_class: int

    # NEW (optional)
    base_ptrue_min: float = 0.0
    require_base_correct: bool = True
    use_diversity: bool = False  # farthest-point by CLIP image embeddings


def filter_manifest(
    df: pd.DataFrame,
    device: str,
    class_names: List[str],
    conf_map: Dict[int, List[int]],
    species_token_fn,
    clip_model_name: str,
    fcfg: FilterCfg,
    batch_size: int = 16,

    # NEW: label consistency via baseline
    baseline_model: Optional[nn.Module] = None,
    baseline_tf=None,
    baseline_batch_size: int = 64,
) -> pd.DataFrame:
    """
    Pipeline:
      1) drop missing/bad images + compute phash
      2) (optional) baseline consistency filter
      3) CLIP margin filter
      4) pHash dedup per (y, method)
      5) keep_per_class per class (optional diversity using CLIP img emb)
    """
    if df.empty:
        return df

    # 1) load + basic quality + phash
    rows = []
    for r in df.to_dict("records"):
        p = r["path"]
        if not os.path.exists(p):
            continue
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                if is_bad_image(im, min_std=float(fcfg.min_std)):
                    continue
                r["phash"] = phash_str(im)
        except Exception:
            continue
        rows.append(r)

    df2 = pd.DataFrame(rows)
    if df2.empty:
        return df2

    # 2) baseline label-consistency (cheap -> do BEFORE CLIP to reduce CLIP work)
    if (baseline_model is not None) and (baseline_tf is not None) and (
        float(fcfg.base_ptrue_min) > 0.0 or bool(fcfg.require_base_correct)
    ):
        df2 = compute_baseline_scores(
            df2, device=device,
            baseline_model=baseline_model,
            baseline_tf=baseline_tf,
            batch_size=int(baseline_batch_size),
        )

        if bool(fcfg.require_base_correct):
            df2 = df2[df2["base_pred"] == df2["y"]].copy()
        if float(fcfg.base_ptrue_min) > 0.0:
            df2 = df2[df2["base_ptrue"] >= float(fcfg.base_ptrue_min)].copy()

        if df2.empty:
            return df2

    # 3) CLIP margin scores
    clip_tok, clip_imgp, clip_model = load_clip(clip_model_name, device)

    df2, img_emb = compute_clip_margin_scores(
        df2, device=device,
        clip_tok=clip_tok, clip_imgp=clip_imgp, clip_model=clip_model,
        class_names=class_names, conf_map=conf_map, species_token_fn=species_token_fn,
        batch_size=int(batch_size),
        return_img_emb=bool(fcfg.use_diversity),
    )

    # free CLIP
    del clip_model, clip_tok, clip_imgp
    if device == "cuda":
        torch.cuda.empty_cache()

    # thresholding
    df2 = df2[
        (df2["clip_margin"] >= float(fcfg.clip_margin_thr)) &
        (df2["clip_own"] >= float(fcfg.clip_own_min))
    ].copy()
    if df2.empty:
        return df2

    # If we requested diversity, we need to keep embeddings aligned with df2 rows.
    # compute_clip_margin_scores returns emb aligned with df BEFORE thresholding,
    # so we need to subset it by remaining indices.
    if bool(fcfg.use_diversity) and (img_emb is not None):
        kept_idx = df2.index.to_numpy()
        img_emb = img_emb[kept_idx]

    # 4) pHash dedup within (y, method)
    kept_groups = []
    emb_groups = []  # keep embeddings aligned with kept_groups if diversity enabled

    if bool(fcfg.use_diversity) and (img_emb is not None):
        # We need stable row order mapping for embeddings
        df2 = df2.reset_index(drop=True)
        img_emb = img_emb.reshape(img_emb.shape[0], -1)

        for (y, method), g in df2.groupby(["y", "method"], sort=False):
            gi = g.index.to_numpy()
            gd = dedup_phash_group(g, phash_hamming_thr=int(fcfg.phash_hamming_thr))
            kept_groups.append(gd)
            # map back to embeddings
            kept_gi = gd.index.to_numpy()  # because gd is subset of g (already reset)
            emb_groups.append(img_emb[kept_gi])
        df3 = pd.concat(kept_groups, ignore_index=True) if kept_groups else df2
        img_emb3 = np.concatenate(emb_groups, axis=0) if emb_groups else None
    else:
        for (y, method), g in df2.groupby(["y", "method"]):
            kept_groups.append(dedup_phash_group(g, phash_hamming_thr=int(fcfg.phash_hamming_thr)))
        df3 = pd.concat(kept_groups, ignore_index=True) if kept_groups else df2
        img_emb3 = None

    if df3.empty:
        return df3

    # 5) final keep_per_class with optional diversity
    out = []
    if bool(fcfg.use_diversity) and (img_emb3 is not None):
        df3 = df3.reset_index(drop=True)
        img_emb3 = img_emb3.reshape(img_emb3.shape[0], -1)

        for y, g in df3.groupby("y", sort=False):
            gi = g.index.to_numpy()
            # score for ordering and seed selection
            scores = (g["clip_margin"].to_numpy() * 10.0 + g["clip_own"].to_numpy()).astype(np.float32)

            if len(g) <= int(fcfg.keep_per_class):
                out.append(g.copy())
                continue

            emb = img_emb3[gi]
            sel_local = _farthest_point_subset(emb, scores=scores, k=int(fcfg.keep_per_class))
            gg = g.iloc[sel_local].copy()
            # keep sorted by quality for readability
            gg = gg.sort_values(["clip_margin", "clip_own"], ascending=False)
            out.append(gg)

        df_out = pd.concat(out, ignore_index=True) if out else df3
        return df_out

    # no diversity: keep top-K by clip scores per class
    for y, g in df3.groupby("y"):
        gg = g.sort_values(["clip_margin", "clip_own"], ascending=False).head(int(fcfg.keep_per_class)).copy()
        out.append(gg)

    return pd.concat(out, ignore_index=True) if out else df3

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import numpy as np
from PIL import Image
import torch

from ..utils.seed import autocast_ctx
from ..diffusion.pipes import Pipes
from .prompts import BG_LIST, class_prompt, neg_with_confusables, safe_inpaint_prompt
from .matting import mask_background_from_trimap, trimap_to_fg_alpha, composite_fg_bg


# -------------------------
# Helpers
# -------------------------

def _resampling():
    # Pillow 10+ moved constants under Image.Resampling
    try:
        return Image.Resampling
    except Exception:
        return Image


def to_sd_size(pil: Image.Image, size: int) -> Image.Image:
    size = int(size)
    size = size - (size % 8)
    R = _resampling()
    return pil.convert("RGB").resize((size, size), R.BICUBIC)


def to_sd_mask(mask: Image.Image, size: int) -> Image.Image:
    size = int(size)
    size = size - (size % 8)
    R = _resampling()
    return mask.convert("L").resize((size, size), R.NEAREST)


def pick_from_seed(items: List[str], seed: int) -> str:
    rng = random.Random(int(seed))
    return items[rng.randrange(len(items))]


def make_generator(seed: int, device: str) -> torch.Generator:
    # Stable and device-correct generator
    dev = "cuda" if str(device).startswith("cuda") else "cpu"
    g = torch.Generator(device=dev)
    return g.manual_seed(int(seed))


def is_black_image(pil_img: Image.Image, thr: int = 5, frac: float = 0.98) -> bool:
    """More robust than mean/std: catches true black outputs but won't reject dark scenes."""
    arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    dark = (arr[..., 0] < thr) & (arr[..., 1] < thr) & (arr[..., 2] < thr)
    return float(dark.mean()) >= float(frac)


# -------------------------
# Retry wrappers
# -------------------------

@torch.no_grad()
def inpaint_retry(
    pipes: Pipes,
    device: str,
    img_in: Image.Image,
    mask_in: Image.Image,
    prompt: str,
    negative: str,
    steps: int,
    guidance: float,
    strength: float,
    seed0: int,
    max_tries: int = 6,
) -> Image.Image:
    last = None
    for k in range(int(max_tries)):
        gen = make_generator(int(seed0) + k, device)
        with autocast_ctx(device):
            out = pipes.inpaint(
                prompt=prompt,
                negative_prompt=negative,
                image=img_in,
                mask_image=mask_in,
                strength=float(strength),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                generator=gen,
            ).images[0]
        last = out
        if not is_black_image(out):
            return out
    return last


@torch.no_grad()
def img2img_retry(
    pipes: Pipes,
    device: str,
    img_in: Image.Image,
    prompt: str,
    negative: str,
    steps: int,
    guidance: float,
    strength: float,
    seed0: int,
    max_tries: int = 4,
) -> Image.Image:
    last = None
    for k in range(int(max_tries)):
        gen = make_generator(int(seed0) + k, device)
        with autocast_ctx(device):
            out = pipes.i2i(
                prompt=prompt,
                negative_prompt=negative,
                image=img_in,
                strength=float(strength),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                generator=gen,
            ).images[0]
        last = out
        if not is_black_image(out):
            return out
    return last


@torch.no_grad()
def t2i_retry(
    pipes: Pipes,
    device: str,
    prompt: str,
    negative: str,
    steps: int,
    guidance: float,
    size: int,
    seed0: int,
    max_tries: int = 6,
) -> Image.Image:
    last = None
    for k in range(int(max_tries)):
        gen = make_generator(int(seed0) + k, device)
        with autocast_ctx(device):
            out = pipes.t2i(
                prompt=prompt,
                negative_prompt=negative,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                generator=gen,
                height=int(size),
                width=int(size),
            ).images[0]
        last = out
        if not is_black_image(out):
            return out
    return last


# -------------------------
# Main class
# -------------------------

@dataclass
class Augmenter:
    cfg: Any
    device: str
    class_names: List[str]
    conf_map: Dict[int, List[int]]
    species_token_fn: Callable[[str], str]
    pipes: Pipes

    @torch.no_grad()
    def inpaint_background(self, img: Image.Image, trimap: Image.Image, class_idx: int, seed: int) -> Image.Image:
        size = int(self.cfg.gen_size)
        R = _resampling()

        img2 = to_sd_size(img, size)
        mask = to_sd_mask(mask_background_from_trimap(trimap, dilate=5), size)

        bg = pick_from_seed(BG_LIST, int(seed))
        prompt = safe_inpaint_prompt(self.class_names[int(class_idx)], self.species_token_fn, bg)
        prompt += ", keep the animal unchanged, preserve face and eyes"
        neg = neg_with_confusables(int(class_idx), self.class_names, self.conf_map)

        out = inpaint_retry(
            pipes=self.pipes, device=self.device,
            img_in=img2, mask_in=mask,
            prompt=prompt, negative=neg,
            steps=max(int(self.cfg.steps_inpaint), 30),
            guidance=6.5,
            strength=float(self.cfg.strength_bg_inpaint),
            seed0=int(seed),
        )

        out_size = out.size[0]
        img2s = img2.resize((out_size, out_size), R.BICUBIC)

        # Less feather to avoid mixing generated bg into the pet area
        alpha = trimap_to_fg_alpha(trimap, size=out_size, feather=7)
        comp = composite_fg_bg(img2s, out, alpha_fg=alpha)
        return comp.resize((size, size), R.BICUBIC)

    @torch.no_grad()
    def small_edit(self, img: Image.Image, class_idx: int, seed: int) -> Image.Image:
        """Classic img2img: may change background slightly."""
        size = int(self.cfg.gen_size)
        R = _resampling()
        img2 = to_sd_size(img, size)

        prompt = class_prompt(self.class_names[int(class_idx)], self.species_token_fn, seed=int(seed))
        prompt += ", same animal, small pose change, keep the same background"
        neg = neg_with_confusables(int(class_idx), self.class_names, self.conf_map)

        out = img2img_retry(
            pipes=self.pipes, device=self.device,
            img_in=img2, prompt=prompt, negative=neg,
            steps=max(int(self.cfg.steps_img2img), 18),
            guidance=max(5.5, float(self.cfg.guidance) - 1.0),
            strength=float(self.cfg.strength_small_edits),
            seed0=int(seed),
        )
        return out.resize((size, size), R.BICUBIC)

    @torch.no_grad()
    def small_edit_fg_only(self, img: Image.Image, trimap: Image.Image, class_idx: int, seed: int) -> Image.Image:
        """Edits pet slightly but restores the original background via trimap compositing."""
        size = int(self.cfg.gen_size)
        R = _resampling()
        img2 = to_sd_size(img, size)

        prompt = class_prompt(self.class_names[int(class_idx)], self.species_token_fn, seed=int(seed))
        prompt += ", same animal, small pose change, keep the same background"
        neg = neg_with_confusables(int(class_idx), self.class_names, self.conf_map)

        edited = img2img_retry(
            pipes=self.pipes, device=self.device,
            img_in=img2, prompt=prompt, negative=neg,
            steps=max(int(self.cfg.steps_img2img), 18),
            guidance=max(5.5, float(self.cfg.guidance) - 1.0),
            strength=float(self.cfg.strength_small_edits),
            seed0=int(seed),
        )

        alpha = trimap_to_fg_alpha(trimap, size=size, feather=7)
        # Keep FG from edited, BG from original img2
        comp = composite_fg_bg(orig=edited, gen=img2, alpha_fg=alpha)
        return comp.resize((size, size), R.BICUBIC)

    @torch.no_grad()
    def text2img(self, class_idx: int, seed: int) -> Image.Image:
        """t2i + refine (i2i) to improve anatomy/eyes."""
        size = int(self.cfg.gen_size)
        R = _resampling()

        prompt = class_prompt(self.class_names[int(class_idx)], self.species_token_fn, seed=int(seed))
        prompt += ", single animal, centered, correct anatomy, natural eyes"
        neg = neg_with_confusables(int(class_idx), self.class_names, self.conf_map)

        base = t2i_retry(
            pipes=self.pipes, device=self.device,
            prompt=prompt, negative=neg,
            steps=max(int(self.cfg.steps_t2i), 35),
            guidance=min(float(self.cfg.guidance), 6.5),
            size=size,
            seed0=int(seed),
        )

        refine_prompt = prompt + ", better face, realistic eyes, no extra limbs"
        refined = img2img_retry(
            pipes=self.pipes, device=self.device,
            img_in=base,
            prompt=refine_prompt,
            negative=neg,
            steps=max(int(self.cfg.steps_img2img), 16),
            guidance=5.5,
            strength=0.18,
            seed0=int(seed) + 999,
        )
        return refined.resize((size, size), R.BICUBIC)

from __future__ import annotations
import random
from typing import Optional, Dict, List, Callable

NEG_BASE = (
    "human, person, people, face, hands, body, skin, "
    "text, watermark, logo, signature, "
    "low quality, blurry, out of focus, jpeg artifacts, "
    "distorted, deformed, disfigured, bad anatomy, bad proportions, "
    "extra limbs, extra legs, extra paws, extra tail, extra head, "
    "missing limbs, missing paws, "
    "bad eyes, missing eyes, extra eyes, crossed eyes, "
    "mutated, "
    "cartoon, painting, illustration, toy, 3d render"
)

SCENES = [
    "in a cozy living room", "in a sunny garden", "on a grassy field",
    "in a snowy park", "in a modern apartment", "in a forest"
]

BG_LIST = [
    "snowy forest background, winter light",
    "beach background, bright sunlight",
    "city street background, evening neon lights",
    "mountain landscape background, golden hour",
    "indoor studio background, softbox lighting",
    "sunny garden background, shallow depth of field",
]


def pick_from_seed(items, seed: int):
    rng = random.Random(int(seed))
    return items[rng.randrange(len(items))]

def class_prompt(
    class_name: str,
    species_token_fn: Callable[[str], str],
    scene: Optional[str] = None,
    seed: int | None = None,
) -> str:
    breed = class_name.replace("_", " ")
    sp = species_token_fn(class_name)  # "cat"/"dog"/"pet"

    if scene is None:
        scene = pick_from_seed(SCENES, seed) if seed is not None else random.choice(SCENES)

    return (
        f"a high-quality realistic photo of a single {breed} {sp}, "
        f"centered, full body, correct anatomy, natural eyes, "
        f"{scene}, sharp focus, natural lighting, high detail"
    )


def neg_with_confusables(class_idx: int, class_names: List[str], conf_map: Dict[int, List[int]]) -> str:
    bad = [NEG_BASE, "multiple animals, two animals"]
    confs = conf_map.get(int(class_idx), [])
    if confs:
        bad.append(", ".join([f"not a {class_names[j].replace('_',' ')}" for j in confs]))
    return ", ".join(bad)



def safe_inpaint_prompt(class_name: str, species_token_fn: Callable[[str], str], bg: str) -> str:
    cls = class_name.replace("_", " ")
    sp = species_token_fn(class_name)
    return (
        f"a realistic photo of a {cls} {sp}, "
        f"same animal, same pose, preserve face and eyes, do not change the animal, "
        f"{bg}, background replaced, high quality"
    )

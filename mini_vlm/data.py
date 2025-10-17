"""Caption tokenizer and synthetic shape-scene definitions."""
import random

import torch

SHAPES = ("circle", "square", "triangle")
COLORS = ("red", "green", "blue", "yellow")
COLOR_RGB = {
    "red": (0.90, 0.10, 0.10),
    "green": (0.10, 0.80, 0.20),
    "blue": (0.10, 0.30, 0.90),
    "yellow": (0.90, 0.85, 0.10),
}


class CaptionTokenizer:
    """Word-level tokenizer for template captions like 'red circle and blue square'."""

    SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
    words = ["and"] + list(COLORS) + list(SHAPES)

    def __init__(self):
        self.itos = list(self.SPECIAL_TOKENS) + self.words
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]
        self.bos_id = self.stoi["<bos>"]
        self.eos_id = self.stoi["<eos>"]
        self.unk_id = self.stoi["<unk>"]
        self.special_ids = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, caption, add_bos=True, add_eos=True):
        """Encode a caption string into a list of token ids."""
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for word in str(caption).lower().split():
            ids.append(self.stoi.get(word, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids, skip_special=True):
        """Decode token ids back into a space-separated string."""
        words = []
        for idx in token_ids:
            idx = int(idx)
            if skip_special and idx in self.special_ids:
                continue
            if 0 <= idx < len(self.itos):
                words.append(self.itos[idx])
        return " ".join(words)


def validate_scene(scene):
    """Validate a scene dict with left/right (shape, color) pairs."""
    if not isinstance(scene, dict) or "left" not in scene or "right" not in scene:
        raise ValueError("scene must be a dict with 'left' and 'right'")
    for side in ("left", "right"):
        shape, color = scene[side]
        if shape not in SHAPES:
            raise ValueError(f"unknown shape: {shape}")
        if color not in COLOR_RGB:
            raise ValueError(f"unknown color: {color}")
    return scene


def caption_for_scene(scene):
    """Return the template caption for a scene, describing the left object then the right."""
    validate_scene(scene)
    (shape1, color1) = scene["left"]
    (shape2, color2) = scene["right"]
    return f"{color1} {shape1} and {color2} {shape2}"


def all_possible_scenes():
    """Enumerate all 3 x 4 x 3 x 4 = 144 (shape, color) object combinations."""
    scenes = []
    for shape1 in SHAPES:
        for color1 in COLORS:
            for shape2 in SHAPES:
                for color2 in COLORS:
                    scenes.append({
                        "left": (shape1, color1),
                        "right": (shape2, color2),
                    })
    return scenes

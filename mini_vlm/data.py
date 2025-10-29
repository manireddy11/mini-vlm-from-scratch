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

def _grid(image_size):
    coords = torch.linspace(-1.0, 1.0, int(image_size))
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return xx, yy


def shape_mask(shape, center_x, center_y, xx, yy):
    """Boolean mask of pixels inside a shape centered at (center_x, center_y)."""
    dx = xx - float(center_x)
    dy = yy - float(center_y)
    if shape == "circle":
        radius = 0.30
        return dx * dx + dy * dy <= radius * radius
    if shape == "square":
        half = 0.26
        return (dx.abs() <= half) & (dy.abs() <= half)
    if shape == "triangle":
        half = 0.30
        return (dy >= -half) & (dy <= half) & (dx.abs() <= (dy + half) / (2.0 * half) * 0.30)
    raise ValueError(f"unknown shape: {shape}")


def render_scene(scene, image_size=16):
    """Render a scene as a float tensor (3, image_size, image_size) on a black background."""
    validate_scene(scene)
    xx, yy = _grid(image_size)
    image = torch.zeros(3, int(image_size), int(image_size), dtype=torch.float32)
    for side, center_x in (("left", -0.45), ("right", 0.45)):
        shape, color = scene[side]
        mask = shape_mask(shape, center_x, 0.0, xx, yy).to(image.dtype)
        rgb = torch.tensor(COLOR_RGB[color], dtype=image.dtype).view(3, 1, 1)
        image = image + mask.unsqueeze(0) * rgb
    return image


class ShapeSceneDataset(torch.utils.data.Dataset):
    """In-memory dataset of synthetic shape scenes with captions and token ids."""

    def __init__(self, n_samples=64, image_size=16, seed=0, tokenizer=None, split="train"):
        if int(n_samples) < 1:
            raise ValueError("n_samples must be >= 1")
        self.n_samples = int(n_samples)
        self.image_size = int(image_size)
        self.split = split
        self.tokenizer = tokenizer or CaptionTokenizer()
        offset = 0 if str(split).startswith("train") else 10007
        rng = random.Random(int(seed) + offset)
        catalogue = all_possible_scenes()
        if self.n_samples <= len(catalogue):
            chosen = rng.sample(catalogue, self.n_samples)
        else:
            chosen = [rng.choice(catalogue) for _ in range(self.n_samples)]
        self.samples = []
        for scene in chosen:
            caption = caption_for_scene(scene)
            token_ids = torch.tensor(self.tokenizer.encode(caption), dtype=torch.long)
            self.samples.append({
                "scene": scene,
                "caption": caption,
                "token_ids": token_ids,
                "image": render_scene(scene, self.image_size),
            })
        self.max_len = max(sample["token_ids"].numel() for sample in self.samples)
        for sample in self.samples:
            ids = sample["token_ids"]
            pad_count = self.max_len - ids.numel()
            if pad_count > 0:
                pad = torch.full((pad_count,), self.tokenizer.pad_id, dtype=torch.long)
                sample["token_ids"] = torch.cat([ids, pad], dim=0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_fn(batch):
    """Stack images and padded token ids from a list of dataset samples."""
    return {
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "token_ids": torch.stack([item["token_ids"] for item in batch], dim=0),
        "captions": [item["caption"] for item in batch],
    }

from dataclasses import asdict, dataclass


@dataclass
class VLMConfig:
    """Hyperparameters for the synthetic-scene Mini VLM demo."""

    seed: int = 0
    image_size: int = 16
    patch_size: int = 4
    max_text_len: int = 8
    max_caption_len: int = 8
    d_model: int = 32
    n_heads: int = 2
    n_image_layers: int = 1
    n_text_layers: int = 1
    n_decoder_layers: int = 1
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    temperature: float = 0.07
    batch_size: int = 8
    train_samples: int = 128
    eval_samples: int = 32
    steps: int = 20
    lr: float = 3e-3
    max_grad_norm: float = 1.0
    eval_every: int = 10
    device: str = "auto"

    def to_dict(self):
        return asdict(self)

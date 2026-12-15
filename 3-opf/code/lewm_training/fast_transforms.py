"""Vectorized replacement for stable_pretraining's ToImage + Resize (ImageNet).

Motivation (measured on this box, 256-sample batch, 8 workers):
    raw uint8 pixels via DataLoader        -> ~494 ms/batch
    stock get_img_preprocessor() pipeline  -> ~2104 ms/batch
The stock pipeline runs torchvision v2 transforms per-frame in a Python loop
(list comprehension over the T dim), which costs ~1.6 s/batch here. Since frames
are already 224x224, Resize is a no-op and the op reduces to one vectorized pass:

    y = (x/255 - mean) / std          on a (T,3,224,224) uint8 tensor

FastImageNetNorm reproduces get_img_preprocessor()'s output (validated bit-exact
by validate_fast_pre.py) at a fraction of the cost.
"""
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FastImageNetNorm:
    """Apply ImageNet normalization to `source` in a `steps` dict, in place-per-key."""

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD, source="pixels", target="pixels"):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.source = source
        self.target = target

    def __call__(self, steps):
        x = steps[self.source]
        steps[self.target] = imagenet_norm(x)
        return steps


def imagenet_norm(x: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """uint8/float (...,3,H,W) -> ImageNet-normalized float32, on x's device.

    Bit-identical to torchvision ToDtype(float32, scale=True) + Normalize:
    multiply by the reciprocal 1/255 (NOT divide), subtract mean, divide std.
    Safe to call on GPU, so pixel normalization can be moved out of the CPU
    DataLoader (where 4x bigger float32 batches cap throughput at ~300 MB/s).
    """
    y = x.to(torch.float32).mul_(1.0 / 255.0)
    m = torch.tensor(mean, dtype=torch.float32, device=y.device).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32, device=y.device).view(1, 3, 1, 1)
    return y.sub_(m).div_(s)

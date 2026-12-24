"""Reproducible model definitions shared by the PyTorch and ONNX backends."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

INPUT_SHAPES: dict[str, tuple[int, ...]] = {
    "resnet18": (3, 224, 224),
    "resnet50": (3, 224, 224),
    "bert-base": (128,),  # token ids
    "mlp": (64,),
}


class SmallMLP(nn.Module):
    """A three-layer MLP used as a small, export-friendly second workload."""

    def __init__(self, in_features: int = 64, hidden: int = 256, classes: int = 10) -> None:
        """Build the three linear layers and their activations."""
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, hidden // 2)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden // 2, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the MLP forward pass."""
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


class BertBase(nn.Module):
    """The BERT-base encoder: 12 layers, 12 heads, 768 wide, 110 million parameters."""

    def __init__(self, vocabulary: int = 30522, width: int = 768, positions: int = 512) -> None:
        super().__init__()
        self.tokens = nn.Embedding(vocabulary, width)
        self.positions = nn.Embedding(positions, width)
        self.norm = nn.LayerNorm(width, eps=1e-12)
        self.layers = nn.ModuleList(BertLayer(width, 12) for _ in range(12))
        self.pooler = nn.Linear(width, width)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Return the pooled vector of the first token."""
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        x = self.norm(x)
        for layer in self.layers:
            x = layer(x)
        return torch.tanh(self.pooler(x[:, 0]))


class BertLayer(nn.Module):
    """One post-norm transformer encoder layer."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        self.output = nn.Linear(width, width)
        self.attention_norm = nn.LayerNorm(width, eps=1e-12)
        self.expand = nn.Linear(width, 4 * width)
        self.act = nn.GELU()
        self.shrink = nn.Linear(4 * width, width)
        self.norm = nn.LayerNorm(width, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run self-attention and the feed-forward block."""
        batch, length, width = x.shape

        def split(y: torch.Tensor) -> torch.Tensor:
            return y.view(batch, length, self.heads, width // self.heads).transpose(1, 2)

        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        weights = (q @ k.transpose(-1, -2) / (width // self.heads) ** 0.5).softmax(-1)
        attended = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        x = self.attention_norm(x + self.output(attended))
        return self.norm(x + self.shrink(self.act(self.expand(x))))


def build_torch_model(name: str, seed: int) -> tuple[nn.Module, tuple[int, ...]]:
    """Build a random-weight model in eval mode and return it with its input shape."""
    torch.manual_seed(seed)
    if name in ("resnet18", "resnet50"):
        import torchvision

        model: nn.Module = getattr(torchvision.models, name)(weights=None)
    elif name == "bert-base":
        model = BertBase()
    elif name == "mlp":
        model = SmallMLP()
    else:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(INPUT_SHAPES)}")
    model.eval()
    return model, INPUT_SHAPES[name]


def make_input(name: str, batch_size: int, seed: int) -> torch.Tensor:
    """Create a deterministic random input: token ids for BERT, float32 otherwise."""
    generator = torch.Generator().manual_seed(seed)
    shape = (batch_size, *INPUT_SHAPES[name])
    if name == "bert-base":
        return torch.randint(0, 30522, shape, generator=generator)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def model_parameter_count(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def model_metadata(model: nn.Module) -> dict[str, Any]:
    """Return stable model metadata stored in the run result."""
    return {
        "parameter_count": model_parameter_count(model),
        "class": type(model).__name__,
    }

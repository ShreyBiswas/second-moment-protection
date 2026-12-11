"""The classifier: a small transformer that reads an example's three tokens and names a class.

Each position adds a position embedding to its token's embedding. Two pre-norm blocks follow, each
of them attention over the three positions and then an MLP, both added back to the residual
stream. The class is read at the last position, the query, through a final norm and a linear head.

A new model is initialised from its seed alone. Every matrix is its own draw, named after its
parameter, so a parameter's initial values do not depend on the other parameters. Every norm
weight starts at 1 and every other vector at 0. The draws are made on the CPU, so the initial
weights do not depend on the device the model is moved to.
"""

import math
import operator

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .task import CLASSES, SEQUENCE_LENGTH, generator, row_count, seed_value

WIDTH = 128
HEADS = 4
BLOCKS = 2
MLP_WIDTH = 512
INITIAL_SCALE = 0.02  # standard deviation of the initial values of every matrix


class Block(nn.Module):
    """One pre-norm block: attention over the positions, then an MLP with exact GELU."""

    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(WIDTH, dtype=torch.float32)
        self.query = nn.Linear(WIDTH, WIDTH, dtype=torch.float32)
        self.key = nn.Linear(WIDTH, WIDTH, dtype=torch.float32)
        self.value = nn.Linear(WIDTH, WIDTH, dtype=torch.float32)
        self.output = nn.Linear(WIDTH, WIDTH, dtype=torch.float32)
        self.mlp_norm = nn.LayerNorm(WIDTH, dtype=torch.float32)
        self.mlp_in = nn.Linear(WIDTH, MLP_WIDTH, dtype=torch.float32)
        self.mlp_out = nn.Linear(MLP_WIDTH, WIDTH, dtype=torch.float32)

    def forward(self, x: Tensor) -> Tensor:
        """float32 (N, 3, 128) to float32 (N, 3, 128). Attention has no mask, and it is written
        out with plain operations: the fused attention kernels give other bits."""
        n, length, _ = x.shape
        head_width = WIDTH // HEADS
        h = self.attention_norm(x)
        q, k, v = (
            part(h).view(n, length, HEADS, head_width).transpose(1, 2)
            for part in (self.query, self.key, self.value)
        )
        # divided by the square root, not multiplied by its inverse, which gives other bits
        scores = q @ k.transpose(-2, -1) / math.sqrt(head_width)
        mixed = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(n, length, WIDTH)
        x = x + self.output(mixed)
        return x + self.mlp_out(F.gelu(self.mlp_in(self.mlp_norm(x))))


class Classifier(nn.Module):
    """The model of one seed at one vocabulary size.

    `seed` and `vocabulary` are plain attributes, so that training can check them against the
    stream. Building a Classifier does not initialise it; `new_model` does.
    """

    def __init__(self, seed: int, vocabulary: int):
        super().__init__()
        self.seed = seed
        self.vocabulary = vocabulary
        self.token_embedding = nn.Embedding(row_count(vocabulary), WIDTH, dtype=torch.float32)
        self.position_embedding = nn.Parameter(
            torch.zeros(SEQUENCE_LENGTH, WIDTH, dtype=torch.float32)
        )
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.final_norm = nn.LayerNorm(WIDTH, dtype=torch.float32)
        self.head = nn.Linear(WIDTH, CLASSES, dtype=torch.float32)

    def forward(self, tokens: Tensor) -> Tensor:
        """int64 token ids (N, 3) to float32 logits (N, 8), read at the query, the last
        position."""
        x = self.token_embedding(tokens) + self.position_embedding
        for block in self.blocks:
            x = block(x)
        return self.head(self.final_norm(x[:, -1]))


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """The device a model is put on. With none named, cuda when it is available and the CPU
    otherwise; a named device is taken as given."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def new_model(
    seed: int, vocabulary: int, *, device: str | torch.device | None = None
) -> Classifier:
    """A new Classifier, initialised from `seed` on the CPU and then moved to `device`.

    Each parameter of two or more dimensions is one float32 standard-normal draw from
    `generator(seed, "model:<parameter name>")`, multiplied by INITIAL_SCALE. Every norm weight is
    1 and every other vector is 0. Every parameter is float32, whatever torch's default dtype,
    and the default dtype and torch's global generator are left as they were found. The
    vocabularies a Task refuses are refused here too.
    """
    seed = seed_value(seed)
    row_count(vocabulary)  # refuses a vocabulary the task refuses
    vocabulary = operator.index(vocabulary)
    # the modules' default initialisation draws from torch's global generator; every value it
    # draws is overwritten below
    with torch.random.fork_rng(devices=[]):
        model = Classifier(seed, vocabulary)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.dim() >= 2:
                array = parameter.detach().numpy()  # shares memory with the parameter
                generator(seed, f"model:{name}").standard_normal(dtype=np.float32, out=array)
                array *= np.float32(INITIAL_SCALE)
            elif name.endswith("norm.weight"):
                parameter.fill_(1.0)
            else:
                parameter.zero_()
    return model.to(resolve_device(device))


def _uninitialised(
    seed: int, vocabulary: int, *, device: str | torch.device | None = None
) -> Classifier:
    """A Classifier on `device` whose parameters hold no meaningful values until a state is
    loaded over them.

    The model is built on the meta device and then given empty storage on `device`, so nothing is
    drawn and torch's global generator is not touched. Only `training._resume` uses it, and it
    loads every parameter from a saved state."""
    with torch.device("meta"):
        model = Classifier(seed, vocabulary)
    return model.to_empty(device=resolve_device(device))

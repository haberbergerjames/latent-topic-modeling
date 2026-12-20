import torch
from torch import nn

from dataclasses import dataclass

from latent_topic_modeling.triton.slot import SlotAttentionFunction

# Configuration Classes
@dataclass
class SlotAttentionConfig:
    n_topics: int = 128
    n_iterations: int = 3
    topic_dim: int = 64
    input_dim: int = 64
    hidden_dim: int = 128
    output_dim: int = 64

@dataclass
class FlashSlotAttentionConfig(SlotAttentionConfig):
    eps: float = 1e-8
    block_n: int = 32
    num_warps: int = 8


class FlashSlotAttention(nn.Module):
    
    def __init__(
        self,
        config: FlashSlotAttentionConfig = None
    ):
        super().__init__()

        self.config = config if config != None else FlashSlotAttentionConfig()

        # Initial Topic Parameterization
        self.initial_slots = nn.Parameter(
            torch.randn(
                1,
                self.config.n_topics,
                self.config.topic_dim,
            )
        )

        # Embedding Layers
        self.k_embed = self.make_projection(
            self.config.input_dim,
            self.config.hidden_dim,
            self.config.topic_dim,
        )

        self.q_embed = self.make_projection(
            self.config.topic_dim,
            self.config.hidden_dim,
            self.config.topic_dim,
        )

        self.v_embed = self.make_projection(
            self.config.input_dim,
            self.config.hidden_dim,
            self.config.topic_dim,
        )

        # Update Cell for Topics
        self.gru = nn.GRUCell(
            self.config.topic_dim,
            self.config.topic_dim,
        )

        # Layer Norm
        self.norm_input = nn.LayerNorm(self.config.input_dim)
        self.norm_slots = nn.LayerNorm(self.config.topic_dim)
        self.norm_mlp = nn.LayerNorm(self.config.topic_dim)

        # Residual Projection
        self.mlp = nn.Sequential(
            nn.Linear(self.config.topic_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.topic_dim),
        )

        # Scale
        self.scale = self.config.topic_dim ** -0.5

        # Output Projection
        self.output_projection = nn.Linear(
            self.config.topic_dim,
            self.config.output_dim,
        )

    @staticmethod
    def make_projection(input_dim, hidden_dim, output_dim):
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x, mask=None, slots=None):
        batch_size = x.shape[0]
        config = self.config

        x = self.norm_input(x)

        k = self.k_embed(x)
        v = self.v_embed(x)

        if mask is None:
            mask = torch.ones(
                x.shape[:2],
                dtype=torch.bool,
                device=x.device,
            )

        if slots is None:
            slots = self.initial_slots.expand(
                batch_size, -1, -1
            )

        for _ in range(config.n_iterations):
            q = self.q_embed(
                self.norm_slots(slots)
            )

            updates, denom = SlotAttentionFunction.apply(
                q,
                k,
                v,
                mask,
                config.eps,
                config.block_n,
                config.num_warps,
            )

            slots = self.gru(
                updates.reshape(-1, config.topic_dim),
                slots.reshape(-1, config.topic_dim),
            ).reshape(
                batch_size,
                config.n_topics,
                config.topic_dim,
            )

            slots = slots + self.mlp(
                self.norm_mlp(slots)
            )

        return self.output_projection(slots)
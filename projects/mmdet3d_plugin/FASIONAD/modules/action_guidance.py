"""High-level action guidance: the ego token queries meta-action embeddings."""
import torch
import torch.nn as nn

# Index 0 is reserved for a missing or unparsable answer.
SPEED_ACTIONS = ('unknown', 'keep', 'stop', 'accelerate', 'decelerate')
DIRECTION_ACTIONS = ('unknown', 'straight', 'left', 'right')

_ALIASES = {
    'acceleration': 'accelerate',
    'accelerations': 'accelerate',
    'deceleration': 'decelerate',
    'decelerations': 'decelerate',
    'deacceleration': 'decelerate',
}


def encode_meta_action(speed, direction):
    """Map VLM words to ``[speed index, direction index]``."""
    speed = _ALIASES.get(speed.strip().lower(), speed.strip().lower())
    direction = direction.strip().lower()
    speed_id = SPEED_ACTIONS.index(speed) if speed in SPEED_ACTIONS else 0
    direction_id = DIRECTION_ACTIONS.index(direction) \
        if direction in DIRECTION_ACTIONS else 0
    return [speed_id, direction_id]


class HighLevelActionGuidance(nn.Module):
    """``T_E = MHA(T_E, A) + T_E`` with learnable meta-action embeddings.

    The output projection starts at zero, so untrained guidance leaves the ego
    token unchanged.
    """

    def __init__(self, embed_dims, num_heads=8):
        super().__init__()
        self.speed_embedding = nn.Embedding(len(SPEED_ACTIONS), embed_dims)
        self.direction_embedding = nn.Embedding(
            len(DIRECTION_ACTIONS), embed_dims)
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.0)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, ego_states, meta_action):
        """
        Args:
            ego_states (Tensor): [T, B, 1, C]
            meta_action (LongTensor): [B, 2] speed and direction indices
        Returns:
            Tensor: [T, B, 1, C]
        """
        fut_ts, bs = ego_states.shape[:2]
        actions = torch.stack([
            self.speed_embedding(meta_action[:, 0]),
            self.direction_embedding(meta_action[:, 1])
        ])  # [2, B, C]
        key = actions.repeat(1, fut_ts, 1)
        query = ego_states.flatten(0, 1).transpose(0, 1)
        update = self.attn(query, key, key, need_weights=False)[0]
        return (query + update).transpose(0, 1).view_as(ego_states)

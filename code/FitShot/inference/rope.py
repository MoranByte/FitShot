"""Extend plain RoPE TABLE capacity without changing angles or model weights."""
import json
from pathlib import Path
import time


def install_rope_capacity(capacity, audit):
    import torch
    from vllm.model_executor.layers.rotary_embedding import (
        RotaryEmbedding,
        GemmaRotaryEmbedding,
    )

    if getattr(RotaryEmbedding, "_fitshot_capacity_patch", False):
        return
    original = RotaryEmbedding.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if (
            type(self) not in (RotaryEmbedding, GemmaRotaryEmbedding)
            or self.max_position_embeddings >= capacity
        ):
            return
        old = self.cos_sin_cache
        previous = self.max_position_embeddings
        self.max_position_embeddings = capacity
        extended = self._compute_cos_sin_cache().to(device=old.device, dtype=old.dtype)
        assert torch.equal(old, extended[: len(old)]), "RoPE original positions changed"
        self.cos_sin_cache = extended
        path = Path(audit)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        unix=time.time(),
                        original_capacity=previous,
                        extended_capacity=capacity,
                        rotary_type=type(self).__name__,
                        original_positions_bitwise_equal=True,
                        position_scaling_changed=False,
                        weights_changed=False,
                    )
                )
                + "\n"
            )

    RotaryEmbedding.__init__ = init
    RotaryEmbedding._fitshot_capacity_patch = True

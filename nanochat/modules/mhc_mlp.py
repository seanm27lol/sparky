import warnings
warnings.filterwarnings("ignore", message=r".*cuda capability supported.*", category=UserWarning)

import torch
import torch.nn as nn
from mhc import MHCLayer

def _get_d_model(config_or_d_model) -> int:
    if isinstance(config_or_d_model, int):
        return config_or_d_model
    for name in ("n_embd", "hidden_size", "d_model", "dim", "model_dim", "n_model"):
        v = getattr(config_or_d_model, name, None)
        if isinstance(v, int):
            return v
    raise AttributeError("Could not infer model dim from config (tried n_embd/hidden_size/d_model/dim/model_dim/n_model).")

class MHCMlp(nn.Module):
    """
    Drop-in replacement for nanochat.gpt.MLP (returns delta only).
    Input/Output: (B, T, D)
    """
    def __init__(self, config_or_d_model, n: int = 4):
        super().__init__()
        d_model = _get_d_model(config_or_d_model)
        assert d_model % n == 0, "d_model must be divisible by n"

        self.d_model = d_model
        self.n = n
        self.c = d_model // n

        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        self.mhc = MHCLayer(hidden_dim=self.c, expansion_rate=n)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert D == self.d_model, f"Expected D={self.d_model}, got {D}"

        # caller passes norm(x); do math in fp32 then cast back
        z = self.in_proj(x.float()).view(B * T, self.n, self.c)
        y = self.mhc(z).view(B, T, D)
        y = self.out_proj(y)
        return y.to(x.dtype)

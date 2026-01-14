"""
Public (sanitized) baseline version of your model.

Core innovations removed:
- DSW_embedding and cross-dimension segment fusion
- 3-channel (raw/median/std) feature construction and conv compression
- RevIN median branches and denorm mixing
- convdsw fusion and the customized encoder input pipeline
- any coefficient-based residual blending that reveals the method

This public version keeps the same class name and forward signature,
and provides a simple, runnable baseline (linear projection).
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pred_len = int(configs.pred_len)
        self.output_attention = bool(getattr(configs, "output_attention", False))

        # expected input length (time steps)
        self.seq_len = int(configs.seq_len)
        self.enc_in = int(getattr(configs, "enc_in", 1))

        # A simple baseline: per-variable linear projection along time dimension
        # Input:  (B, seq_len, C)
        # Output: (B, pred_len, C)
        self.proj = nn.Linear(self.seq_len, self.pred_len)

    def forward(
        self,
        x_enc,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        batch_y=None,
        enc_self_mask=None,
        dec_self_mask=None,
        dec_enc_mask=None
    ):
        """
        Compatible with both:
        - x_enc shape: (B, T, C)            (standard)
        - x_enc shape: (B, T, 3, C) or (B, T, K, C)  (multi-channel/stat features)
          -> public version uses only the first channel as "raw".
        """

        # ---- sanitize input ----
        if x_enc.dim() == 4:
            # Use only the first channel (raw) and drop other channels
            # Original innovation used raw/median/std etc. We intentionally remove them here.
            x = x_enc[:, :, 0, :]  # (B, T, C)
        elif x_enc.dim() == 3:
            x = x_enc  # (B, T, C)
        else:
            raise ValueError(f"Unexpected x_enc shape: {tuple(x_enc.shape)}")

        B, T, C = x.shape
        if T != self.seq_len:
            # be robust: allow different T but still project last seq_len if longer
            if T > self.seq_len:
                x = x[:, -self.seq_len:, :]
                T = self.seq_len
            else:
                # pad with zeros if shorter
                pad_len = self.seq_len - T
                pad = torch.zeros((B, pad_len, C), device=x.device, dtype=x.dtype)
                x = torch.cat([pad, x], dim=1)
                T = self.seq_len

        # ---- baseline forecasting ----
        # project along time dimension per variable
        x_t = x.permute(0, 2, 1)          # (B, C, T)
        y_t = self.proj(x_t)              # (B, C, pred_len)
        y = y_t.permute(0, 2, 1).contiguous()  # (B, pred_len, C)

        if self.output_attention:
            # No attention maps in this public baseline
            return y, None
        return y


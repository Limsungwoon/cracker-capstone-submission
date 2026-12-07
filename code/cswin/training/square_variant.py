"""Swin-style 7x7 shifted square window GEOMETRY for the user's pinned CSWinUNETR.

Precisely one computational change relative to upstream CSWinBlock.forward:
  non-global attention window (H, stripe_w)/(stripe_w, W) -> (w,w).
Kept unchanged: 2 independent channel/head branches, Q and multiscale K/V,
LePE, attention projection, residual/MLP, SDSConv, decoder and global stage.
Odd blocks shift w//2 pixels on BOTH axes. This is NOT canonical Swin W-MSA
(with relative position bias/single branch), and should not be described as such.
No upstream file is edited: temporary Python class injection occurs only at init.
"""
from __future__ import annotations
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

SQUARE_WINDOWS = (7, 7, 7, 7)  # fourth stage is GLOBAL and remains unchanged
ORIGINAL_STRIPES = (1, 2, 7, 7)


def _imports(third_party_root):
    p = str((Path(third_party_root) / 'CSWinUNETR').resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    module = import_module('cswinunetr.models.cswinunetr')
    attention = import_module('cswinunetr.models.attention')
    return module, attention


def square_block_type(attention):
    class SquareWindowCSWinBlock(attention.CSWinBlock):
        """Same parameters as upstream; change ONLY forward partition geometry."""
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            spatial = x.shape[2:]
            shortcut = x.movedim(1, -1)
            normalized = self.norm1(shortcut).movedim(-1, 1)
            padding = tuple((-size) % self.stripe_width for size in spatial)
            pad = tuple(value for amount in padding[::-1] for value in (0, amount))
            padded = F.pad(normalized, pad).movedim(1, -1)
            valid = F.pad(
                torch.ones((1, 1, *spatial), device=x.device, dtype=torch.bool), pad
            ).movedim(1, -1)
            axes = tuple(range(1, self.spatial_dims + 1))
            if self.shift:
                padded = torch.roll(padded, (-self.shift,) * self.spatial_dims, axes)
                valid = torch.roll(valid, (-self.shift,) * self.spatial_dims, axes)
            padded_shape = padded.shape[1:-1]
            channel_groups = padded.chunk(len(self.attentions), dim=-1)
            outputs = []
            for attention_branch, branch in zip(self.attentions, channel_groups):
                # THE ONLY ATTENTION GEOMETRY CHANGE:
                # upstream non-global: (H, w) or (w, W); here: (w, w).
                window = (
                    tuple(padded_shape) if self.global_attention
                    else (self.stripe_width,) * self.spatial_dims
                )
                mask = (
                    attention.attention_mask(padded_shape, window, self.shift, valid)
                    if self.shift or any(padding) else None
                )
                outputs.append(attention_branch(branch, window, mask))
            out = self.proj(torch.cat(outputs, dim=-1))
            if self.shift:
                out = torch.roll(out, (self.shift,) * self.spatial_dims, axes)
            out = out[(slice(None), *(slice(0, size) for size in spatial), slice(None))]
            out = shortcut + self.drop_path(out)
            out = out + self.drop_path(self.mlp(self.norm2(out)))
            return out.movedim(-1, 1).contiguous()
    SquareWindowCSWinBlock.__name__ = 'SquareWindowCSWinBlock'
    return SquareWindowCSWinBlock


@contextmanager
def _class_override(module, replacement):
    original = module.CSWinBlock
    module.CSWinBlock = replacement
    try:
        yield
    finally:
        module.CSWinBlock = original


def build_net(third_party_root, *, variant='square', device='cpu', use_checkpoint=True):
    if variant not in ('square', 'stripe'):
        raise ValueError('variant must be square or stripe')
    model_mod, attn_mod = _imports(third_party_root)
    settings = dict(in_channels=3, out_channels=2, spatial_dims=2,
                    feature_size=48, depths=(2, 2, 2, 2), use_checkpoint=use_checkpoint)
    if variant == 'square':
        replacement = square_block_type(attn_mod)
        with _class_override(model_mod, replacement):
            net = model_mod.CSWinUNETR(stripe_widths=SQUARE_WINDOWS, **settings)
    else:
        net = model_mod.CSWinUNETR(stripe_widths=ORIGINAL_STRIPES, **settings)
    return net.to(device)


class BinaryLogits(torch.nn.Module):
    """Exactly the binary wrapping used in prior E0: logit = z_crack - z_bg."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = self.net(x)
        if y.ndim != 4 or y.shape[1] != 2 or y.shape[-2:] != x.shape[-2:]:
            raise RuntimeError(f'Unexpected segmentation output shape: {tuple(y.shape)}')
        return y[:, 1:2] - y[:, 0:1]


def build_binary_model(third_party_root, *, variant='square', device='cpu', use_checkpoint=True):
    return BinaryLogits(build_net(third_party_root, variant=variant,
                                  device=device, use_checkpoint=use_checkpoint)).to(device)


def parameter_signature(model):
    return {key: tuple(value.shape) for key, value in model.state_dict().items()}


def assert_shape_compatible(third_party_root):
    """This experiment must be state_dict-shape identical to original CSWinUNETR."""
    original = build_binary_model(third_party_root, variant='stripe', device='cpu',
                                  use_checkpoint=False)
    candidate = build_binary_model(third_party_root, variant='square', device='cpu',
                                   use_checkpoint=False)
    a, b = parameter_signature(original), parameter_signature(candidate)
    if a != b:
        only_old = list(a.keys() - b.keys())[:10]
        only_new = list(b.keys() - a.keys())[:10]
        different = [(k, a[k], b[k]) for k in (a.keys() & b.keys()) if a[k] != b[k]][:10]
        raise RuntimeError(f'Weight shapes changed! old_only={only_old}, new_only={only_new}, different={different}')
    params = sum(p.numel() for p in candidate.parameters())
    audit = {'parameter_count_each': params, 'state_dict_tensor_count_each': len(a),
             'parameter_shapes_identical': True, 'new_trainable_parameters': 0,
             'square_window_sizes': list(SQUARE_WINDOWS),
             'original_stripe_widths': list(ORIGINAL_STRIPES),
             'square_block_count': sum(type(x).__name__ == 'SquareWindowCSWinBlock'
                                       for x in candidate.modules()),
             'global_stage_unmodified': True}
    del original, candidate
    return audit


def load_shared_checkpoint(model, checkpoint):
    weights = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    if not isinstance(weights, dict) or not weights or not all(torch.is_tensor(v) for v in weights.values()):
        raise ValueError('Expected a pure state_dict, not optimizer/full checkpoint')
    model.load_state_dict(weights, strict=True)
    return {'loaded_state_dict_tensors': len(weights), 'strict_load': True}

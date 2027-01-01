"""Restore named trainable tensors, independent of the adapter's export format."""

import torch

from ..files import UserError


@torch.no_grad()
def restore_parameters(tensors, params):
    if tensors.keys() != params.keys():
        raise UserError("可训练张量键不匹配，无法恢复")
    for key, param in params.items():
        src = tensors[key]
        if (src.shape != param.shape or not src.is_floating_point()
                or not torch.isfinite(src.to(dtype=param.dtype)).all()):
            raise UserError(f"参数形状或数值错误 {key}")
    for key, param in params.items():
        param.copy_(tensors[key])

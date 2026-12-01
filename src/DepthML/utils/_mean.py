from math import prod

from depthtensor import DTypeLike, Tensor, mean

from .get_xp import get_xp
from ._grad import is_grad_enabled

def _stable_mean(
    x: Tensor,
    axes: tuple[int, ...],
    *,
    keepdims: bool = False,
    dtype: DTypeLike | None = None,
) -> Tensor:
    xp = get_xp(x.data)
    work_dtype = xp.result_type(x.dtype, xp.float64)
    n = prod(x.shape[axis] for axis in axes)

    if x.dtype == work_dtype and n:
        # Scale slices whose sum could overflow.
        largest = xp.max(xp.abs(x.data), axis=axes, keepdims=True)
        limit = xp.finfo(work_dtype).max / n
        scale = xp.where(xp.isfinite(largest) & (largest >= limit), largest, 1)
        data = (x.data / scale).mean(axis=axes, keepdims=True) * scale

        if not keepdims:
            data = xp.squeeze(data, axis=axes)
    else:
        data = x.data.mean(axis=axes, keepdims=keepdims, dtype=work_dtype)

    if dtype is not None:
        data = data.astype(dtype, copy=False)

    result = Tensor(data, device=x.device, requires_grad=x.requires_grad and is_grad_enabled())

    if result.requires_grad:
        mean.link(result, x, axes, keepdims)

    return result

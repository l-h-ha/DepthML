from contextlib import nullcontext
from math import isfinite, isinf, sqrt

import numpy as np
from .get_xp import get_xp

###
###
###

def _sum_squares(grads, divisor=1.0):
    totals = {}

    with np.errstate(over="ignore", under="ignore"):
        for grad, xp, device in grads:
            with device if device is not None else nullcontext():
                if divisor != 1.0:
                    grad = xp.divide(grad, divisor, dtype=xp.float64)

                norm_sq = xp.sum(xp.square(grad, dtype=xp.float64))
                device_id = None if device is None else device.id
                totals[device_id] = totals.get(device_id, 0.0) + norm_sq

    return sum(float(norm_sq) for norm_sq in totals.values())

def clip_grad_norm(parameters, max_norm):
    """
    Clip gradients in place using their combined L2 norm.

    Parameters
    ----------
    parameters : iterable of Tensor or (str, Tensor)
        Trainable parameters with gradients to clip. Each tensor is counted once.
    max_norm : float
        Non-negative norm limit.

    Returns
    -------
    float
        Norm before clipping.
    """
    if not max_norm >= 0:
        raise ValueError("max_norm must be non-negative.")

    grads = []
    seen = set()

    for parameter in parameters:
        param = parameter[1] if isinstance(parameter, tuple) else parameter
        grad = param.grad
        param_id = id(param)

        if not param.requires_grad or grad is None or param_id in seen:
            continue

        seen.add(param_id)
        xp = get_xp(grad)
        device = None if xp is np else grad.device
        grads.append((grad, xp, device))

    divisor = 1.0
    norm = sqrt(_sum_squares(grads))

    if norm == 0.0 or isinf(norm):
        # Rescale finite gradients whose squares underflow or overflow float64.
        largest = 0.0

        for grad, xp, device in grads:
            with device if device is not None else nullcontext():
                if grad.size:
                    largest = max(largest, float(xp.max(xp.abs(grad))))

        if largest > 0.0 and isfinite(largest):
            divisor = largest
            norm = sqrt(_sum_squares(grads, divisor))

    total_norm = norm * divisor

    if total_norm > max_norm:
        scale = max_norm / norm
        for grad, xp, device in grads:
            with device if device is not None else nullcontext():
                values = grad if divisor == 1.0 else xp.divide(grad, divisor, dtype=xp.float64)
                xp.multiply(values, scale, dtype=xp.float64, out=grad)

    return total_norm

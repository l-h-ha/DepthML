from collections.abc import Iterable
from contextlib import nullcontext
from .base_optimizer import BaseOptimizer, _Parameter, _ParameterGroup, _state_layout
from ..utils import get_xp

###
###
###

class RMSprop(BaseOptimizer):
    """Scale updates by a moving average of squared gradients."""

    _group_options = ("learning_rate", "rho", "epsilon", "weight_decay")
    _settings = dict.fromkeys(_group_options, float)
    _buffers = ("v",)

    def __init__(
        self,
        parameters: Iterable[_Parameter | _ParameterGroup],
        learning_rate: float = 0.001,
        rho: float = 0.9,
        epsilon: float = 1e-7,
        weight_decay: float = 0.0,
        name: str = "RMSprop",
    ) -> None:
        """
        Set up RMSprop.

        Parameters
        ----------
        parameters : iterable
            Tensors, named tensors, or groups with `params` and optimizer options.
        learning_rate : float, optional
            Step size.
        rho : float, optional
            Squared gradient decay.
        epsilon : float, optional
            Added to the denominator for stability.
        weight_decay : float, optional
            L2 penalty coefficient.
        name : str, optional
            Optimizer name.
        """
        self.learning_rate = learning_rate
        self.rho = rho
        self.epsilon = epsilon
        self.weight_decay = weight_decay

        self.v = {}
        super().__init__(parameters=parameters, name=name)

    def step(self) -> None:
        """Apply one RMSprop update per parameter with a gradient."""
        for param, options in self._group_tensors():
            if not param.requires_grad or param.grad is None:
                continue

            param_id = id(param)
            data = param.data
            xp = get_xp(data)
            device, layout = _state_layout(data, xp)

            with device if device is not None else nullcontext():
                if param_id not in self.v or not self._has_state(param, layout):
                    dtype = xp.promote_types(data.dtype, xp.float32)
                    self.v[param_id] = xp.zeros_like(data, dtype=dtype)
                    self._set_state_layout(param, layout)

                v = self.v[param_id]
                grad = param.grad.astype(v.dtype, copy=False)
                weight_decay = options["weight_decay"]

                if weight_decay > 0:
                    grad = grad + weight_decay * data.astype(v.dtype, copy=False)

                rho = options["rho"]
                v[...] = rho * v + ((1.0 - rho) * grad) * grad
                param.data -= options["learning_rate"] * grad / (xp.sqrt(v) + options["epsilon"])

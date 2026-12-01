from collections.abc import Iterable
from contextlib import nullcontext
from .base_optimizer import BaseOptimizer, _Parameter, _ParameterGroup, _state_layout
from ..utils import get_xp

###
###
###

class SGD(BaseOptimizer):
    """Stochastic gradient descent with momentum and L2 weight decay."""

    _group_options = ("learning_rate", "momentum", "weight_decay")
    _settings = dict.fromkeys(_group_options, float)
    _buffers = ("velocities",)

    def __init__(
        self,
        parameters: Iterable[_Parameter | _ParameterGroup],
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        name: str = "SGD",
    ) -> None:
        """
        Set up SGD.

        Parameters
        ----------
        parameters : iterable
            Tensors, named tensors, or groups with `params` and optimizer options.
        learning_rate : float, optional
            Step size.
        momentum : float, optional
            Velocity decay.
        weight_decay : float, optional
            L2 penalty coefficient.
        name : str, optional
            Optimizer name.
        """
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay

        self.velocities = {}
        super().__init__(parameters=parameters, name=name)

    def step(self) -> None:
        """Apply one SGD update per parameter with a gradient."""
        for param, options in self._group_tensors():
            if not param.requires_grad or param.grad is None:
                continue

            param_id = id(param)
            data = param.data
            xp = get_xp(data)
            device, layout = _state_layout(data, xp)

            with device if device is not None else nullcontext():
                if param_id not in self.velocities or not self._has_state(param, layout):
                    dtype = xp.promote_types(data.dtype, xp.float32)
                    self.velocities[param_id] = xp.zeros_like(data, dtype=dtype)
                    self._set_state_layout(param, layout)

                v = self.velocities[param_id]
                grad = param.grad.astype(v.dtype, copy=False)
                weight_decay = options["weight_decay"]

                if weight_decay > 0:
                    grad = grad + weight_decay * data.astype(v.dtype, copy=False)

                v *= options["momentum"]
                v += grad
                param.data -= options["learning_rate"] * v

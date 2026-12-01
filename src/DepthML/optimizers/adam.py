from collections.abc import Iterable
from contextlib import nullcontext
from math import sqrt

import numpy as np

from .base_optimizer import BaseOptimizer, _Parameter, _ParameterGroup, _state_layout
from ..utils import get_xp

###
###
###

class Adam(BaseOptimizer):
    """Update parameters using bias-corrected gradient moments."""

    _group_options = ("learning_rate", "beta_1", "beta_2", "epsilon", "weight_decay")
    _settings = dict.fromkeys(_group_options, float)
    _settings["t"] = int
    _buffers = ("m", "v")
    _counters = ("_steps",)
    _decoupled_decay = False

    def __init__(
        self,
        parameters: Iterable[_Parameter | _ParameterGroup],
        learning_rate: float = 0.001,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-7,
        weight_decay: float = 0.0,
        name: str = "adam",
    ) -> None:
        """
        Set up Adam.

        Parameters
        ----------
        parameters : iterable
            Tensors, named tensors, or groups with `params` and optimizer options.
        learning_rate : float, optional
            Step size.
        beta_1 : float, optional
            First moment decay in [0, 1).
        beta_2 : float, optional
            Second moment decay in [0, 1).
        epsilon : float, optional
            Added to the denominator for stability.
        weight_decay : float, optional
            L2 penalty coefficient.
        name : str, optional
            Optimizer name.
        """
        self.learning_rate = learning_rate
        self.beta_1 = self._setting_value("beta_1", beta_1)
        self.beta_2 = self._setting_value("beta_2", beta_2)
        self.epsilon = epsilon
        self.weight_decay = weight_decay

        self.m = {}
        self.v = {}
        self.t = 0
        self._steps = {}
        super().__init__(parameters=parameters, name=name)

    def _setting_value(self, name: str, value):
        value = super()._setting_value(name, value)

        if name in ("beta_1", "beta_2") and not 0 <= value < 1:
            raise ValueError(f"{name} must be in [0, 1).")

        return value

    def step(self) -> None:
        """Apply one Adam update per parameter with a gradient."""
        if not self._param_groups:
            self._setting_value("beta_1", self.beta_1)
            self._setting_value("beta_2", self.beta_2)

        self.t += 1

        for param, options in self._group_tensors():
            if not param.requires_grad or param.grad is None:
                continue

            param_id = id(param)
            data = param.data
            xp = get_xp(data)
            device, layout = _state_layout(data, xp)

            with device if device is not None else nullcontext():
                if param_id not in self.m or not self._has_state(param, layout):
                    dtype = xp.promote_types(data.dtype, xp.float32)
                    self.m[param_id] = xp.zeros_like(data, dtype=dtype)
                    self.v[param_id] = xp.zeros_like(data, dtype=dtype)
                    self._steps[param_id] = 0
                    self._set_state_layout(param, layout)

                m = self.m[param_id]
                v = self.v[param_id]
                grad = param.grad.astype(m.dtype, copy=False)
                learning_rate = options["learning_rate"]
                weight_decay = options["weight_decay"]

                if weight_decay > 0 and not self._decoupled_decay:
                    grad = grad + weight_decay * data.astype(m.dtype, copy=False)

                t = self._steps[param_id] + 1
                beta_1, beta_2 = options["beta_1"], options["beta_2"]
                m[...] = beta_1 * m + (1.0 - beta_1) * grad
                v[...] = beta_2 * v + ((1.0 - beta_2) * grad) * grad

                m_hat = m / (1.0 - beta_1**t)
                std = xp.sqrt(v) / sqrt(1.0 - beta_2**t)

                if self._decoupled_decay and weight_decay > 0:
                    dtype = np.result_type(type(learning_rate), type(weight_decay), np.float64)
                    decay = dtype.type(learning_rate) * dtype.type(weight_decay)
                    param.data *= m.dtype.type(1.0 - decay)

                param.data -= learning_rate * m_hat / (std + options["epsilon"])
                self._steps[param_id] = t

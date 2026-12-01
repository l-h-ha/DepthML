from collections.abc import Iterable

from .adam import Adam
from .base_optimizer import _Parameter, _ParameterGroup

class AdamW(Adam):
    """
    Apply Adam with weight decay outside the gradient update.

    Parameters
    ----------
    parameters : iterable
        Tensors, named tensors, or groups with `params` and optimizer options.
    learning_rate : float, optional
        Step size.
    beta_1, beta_2 : float, optional
        Moment decay rates in [0, 1).
    epsilon : float, optional
        Added to the denominator for stability.
    weight_decay : float, optional
        Weight decay coefficient.
    name : str, optional
        Optimizer name.
    """
    _decoupled_decay = True

    def __init__(
        self,
        parameters: Iterable[_Parameter | _ParameterGroup],
        learning_rate: float = 0.001,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
        name: str = "adamw",
    ) -> None:
        super().__init__(parameters, learning_rate, beta_1, beta_2, epsilon, weight_decay, name)

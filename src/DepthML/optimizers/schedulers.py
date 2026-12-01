from collections.abc import Callable, Mapping
from math import cos, isfinite, pi
from numbers import Integral, Real

from .base_optimizer import BaseOptimizer

###
###
###

def _step_count(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        constraint = "positive" if minimum else "nonnegative"
        raise ValueError(f"{name} must be a {constraint} integer.")

    return int(value)

def _rate_value(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")

    return float(value)

class _Scheduler:
    _settings: tuple[str, ...] = ()

    def __init__(self, optimizer: BaseOptimizer, min_lr: float = 0.0) -> None:
        self.optimizer = optimizer
        self.min_lr = min_lr
        self._base_lrs = tuple(self._check_base_lr(rate) for rate in optimizer._learning_rates())
        self._group_layout = optimizer._group_layout
        self._steps = 0

    def _check_base_lr(self, value: float) -> float:
        rate = _rate_value(value, "learning_rate")

        if rate < self.min_lr:
            raise ValueError("min_lr must be at most the starting learning rate.")

        return rate

    def _rate(self, base_lr: float, steps: int) -> float:
        raise NotImplementedError

    def _check_groups(self) -> None:
        if self.optimizer._group_layout is self._group_layout:
            return

        if len(self.optimizer._learning_rates()) != len(self._base_lrs):
            raise ValueError("Scheduler parameter group counts must match.")

        raise ValueError("Scheduler parameter groups changed.")

    def step(self) -> None:
        """Set the rate for the next update. Call after an update or epoch."""
        self._check_groups()

        steps = self._steps + 1
        rates = tuple(self._rate(base_lr, steps) for base_lr in self._base_lrs)
        self.optimizer._set_learning_rates(rates)
        self._steps = steps

    def state_dict(self) -> dict:
        """Return the schedule settings, starting rates, and steps taken."""
        rates = self._base_lrs[0] if len(self._base_lrs) == 1 else list(self._base_lrs)
        return {
            "type": type(self).__name__,
            "settings": {name: getattr(self, name) for name in self._settings},
            "base_lr": rates,
            "steps": self._steps,
        }

    def load_state_dict(self, state: Mapping) -> None:
        """
        Restore the schedule and set the optimizer's learning rate.

        Parameters
        ----------
        state : mapping
            State from a scheduler of the same type and settings.
        """
        self._prepare_state_dict(state)()

    def _prepare_state_dict(self, state: Mapping, *, restore_rates: bool = True) -> Callable[[], None]:
        current = self.state_dict()

        if (
            not isinstance(state, Mapping) or state.keys() != current.keys()
            or state["type"] != current["type"] or state["settings"] != current["settings"]
        ):
            raise ValueError("Scheduler type and settings must match.")

        self._check_groups()
        saved_rates = state["base_lr"]

        if not isinstance(saved_rates, (list, tuple)):
            saved_rates = (saved_rates,)

        if len(saved_rates) != len(self.optimizer._learning_rates()):
            raise ValueError("Scheduler parameter group counts must match.")

        base_lrs = tuple(self._check_base_lr(rate) for rate in saved_rates)
        steps = _step_count(state["steps"], "steps", 0)
        rates = tuple(self._rate(base_lr, steps) for base_lr in base_lrs) if restore_rates else None

        def restore() -> None:
            if rates is not None:
                self.optimizer._set_learning_rates(rates)

            self._base_lrs = base_lrs
            self._steps = steps

        return restore

###
###
###

class StepLR(_Scheduler):
    """
    Drop the learning rate at fixed intervals.

    Parameters
    ----------
    optimizer : BaseOptimizer
        Optimizer to update.
    step_size : int
        Number of scheduler steps between drops.
    gamma : float, optional
        Factor in [0, 1] applied at each drop.
    """
    _settings = ("step_size", "gamma")

    def __init__(self, optimizer: BaseOptimizer, step_size: int, gamma: float = 0.1) -> None:
        self.step_size = _step_count(step_size, "step_size", 1)
        self.gamma = _rate_value(gamma, "gamma")

        if self.gamma > 1:
            raise ValueError("gamma must be at most 1.")

        super().__init__(optimizer)

    def _rate(self, base_lr: float, steps: int) -> float:
        return base_lr * self.gamma**(steps // self.step_size)

class CosineAnnealingLR(_Scheduler):
    """
    Lower the learning rate along a cosine curve, then hold it at min_lr.

    Parameters
    ----------
    optimizer : BaseOptimizer
        Optimizer to update.
    total_steps : int
        Scheduler steps before reaching min_lr.
    min_lr : float, optional
        Final learning rate. Defaults to zero.
    """
    _settings = ("total_steps", "min_lr")

    def __init__(self, optimizer: BaseOptimizer, total_steps: int, min_lr: float = 0.0) -> None:
        self.total_steps = _step_count(total_steps, "total_steps", 1)
        super().__init__(optimizer, min_lr=_rate_value(min_lr, "min_lr"))

    def _rate(self, base_lr: float, steps: int) -> float:
        progress = min(steps, self.total_steps) / self.total_steps
        weight = (1 + cos(pi * progress)) / 2
        return self.min_lr + (base_lr - self.min_lr) * weight

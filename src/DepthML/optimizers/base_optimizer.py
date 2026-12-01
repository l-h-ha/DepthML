from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import nullcontext
from weakref import ReferenceType, ref

import numpy as np
from depthtensor import Tensor
from ..utils.get_xp import get_xp

###
###
###

_Parameter = Tensor | tuple[str, Tensor]
_ParameterGroup = Mapping[str, object]

def _state_layout(data, xp):
    device = None if xp is np else data.device
    device_id = None if device is None else device.id
    return device, (data.shape, data.dtype, device_id)

def _state_number(name: str, value, kind: type):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid optimizer value for {name}.")

    if kind is int:
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")

        return int(value)

    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number.")

    return value

def _tensor(parameter: _Parameter) -> Tensor:
    return parameter if isinstance(parameter, Tensor) else parameter[1]

###
###
###

class BaseOptimizer:
    """Update each parameter once using its gradient."""

    _settings: dict[str, type] = {}
    _group_options: tuple[str, ...] = ()
    _buffers: tuple[str, ...] = ()
    _counters: tuple[str, ...] = ()

    def __init__(self, parameters: Iterable[_Parameter | _ParameterGroup], name: str = "optimizer") -> None:
        self.name = name
        self._param_groups = []
        self._group_layout = None
        self.parameters = parameters
        self._layouts = {}

    @property
    def parameters(self) -> list[_Parameter]:
        """Return the parameter list in update order."""
        if self._param_groups:
            return [param for group in self._param_groups for param in group["params"]]

        return self._parameters

    @parameters.setter
    def parameters(self, parameters: Iterable[_Parameter | _ParameterGroup]) -> None:
        entries = parameters if isinstance(parameters, list) else list(parameters)

        if not any(isinstance(entry, Mapping) for entry in entries):
            self._parameters = entries
            self._param_groups = []
            self._group_layout = None
            return

        groups = []
        seen = set()
        defaults = self._group_defaults()

        for entry in entries:
            if not isinstance(entry, Mapping) or "params" not in entry:
                raise ValueError("Each parameter group needs a params iterable.")
            if entry.keys() - defaults.keys() - {"params"}:
                raise ValueError("Unknown parameter group option.")

            options = {
                name: self._setting_value(name, entry.get(name, value))
                for name, value in defaults.items()
            }
            params = {}

            for param in entry["params"]:
                tensor = _tensor(param)

                if not isinstance(tensor, Tensor):
                    raise TypeError("Parameter groups need tensors or named tensors.")

                params.setdefault(id(tensor), param)

            if seen.intersection(params):
                raise ValueError("A parameter can only belong to one group.")

            seen.update(params)
            groups.append({"params": list(params.values()), **options})

        if len(groups) != len(self._param_groups) or any(
            [id(_tensor(param)) for param in group["params"]] != [id(_tensor(param)) for param in old["params"]]
            for group, old in zip(groups, self._param_groups)
        ):
            self._group_layout = object()

        self._parameters = []
        self._param_groups = groups

    @property
    def param_groups(self) -> list[dict]:
        """Return copies of the parameter groups and their settings."""
        return [{**group, "params": list(group["params"])} for group in self._groups()]

    def _group_defaults(self) -> dict:
        return {name: getattr(self, name) for name in self._group_options}

    def _setting_value(self, name: str, value):
        return _state_number(name, value, self._settings[name])

    def _groups(self) -> list[dict]:
        return self._param_groups or [{"params": self._parameters, **self._group_defaults()}]

    def _learning_rates(self) -> tuple[float, ...]:
        if not self._param_groups:
            return (self.learning_rate,)

        return tuple(group["learning_rate"] for group in self._param_groups)

    def _set_learning_rates(self, rates: tuple[float, ...]) -> None:
        if len(rates) != (len(self._param_groups) or 1):
            raise ValueError("Scheduler parameter group counts must match.")

        if self._param_groups:
            for group, rate in zip(self._param_groups, rates):
                group["learning_rate"] = rate
        else:
            self.learning_rate, = rates

    def _has_state(self, param: Tensor, layout) -> bool:
        saved = self._layouts.get(id(param))
        return (
            saved is not None
            and isinstance(saved[0], ReferenceType)
            and saved[0]() is param
            and saved[1] == layout
        )

    def _set_state_layout(self, param: Tensor, layout) -> None:
        self._layouts[id(param)] = (ref(param), layout)

    def _group_tensors(self) -> Iterator[tuple[Tensor, dict]]:
        seen = set()

        for group in self._groups():
            for parameter in group["params"]:
                param = _tensor(parameter)
                param_id = id(param)

                if param_id not in seen:
                    seen.add(param_id)
                    yield param, group

    def _tensors(self) -> Iterator[Tensor]:
        return (param for param, _ in self._group_tensors())

    def zero_grad(self) -> None:
        """Zero active gradients and clear frozen gradients."""
        for param in self._tensors():
            if param.grad is None:
                continue

            if param.requires_grad:
                param.zero_grad()
            else:
                param.grad = None

    ###
    ###
    ###

    def state_dict(self) -> dict:
        """
        Copy optimizer settings and buffers to CPU.

        Returns
        -------
        dict
            State for the current parameter order.
        """
        settings = {name: self._setting_value(name, getattr(self, name)) for name in self._settings}
        parameters = []

        for param in self._tensors():
            data = param.data
            xp = get_xp(data)
            device, layout = _state_layout(data, xp)
            param_id = id(param)
            state = {}

            if self._has_state(param, layout):
                with device if device is not None else nullcontext():
                    for name in self._buffers:
                        buffer = getattr(self, name)[param_id]
                        state[name] = buffer.copy() if xp is np else xp.asnumpy(buffer)

                for name in self._counters:
                    state[name] = _state_number(name, getattr(self, name)[param_id], int)

            parameters.append({"shape": list(data.shape), "dtype": data.dtype.str, "state": state})

        state = {"type": type(self).__name__, "settings": settings, "parameters": parameters}

        if self._param_groups:
            state["groups"] = [
                {"size": len(group["params"]), "settings": {name: group[name] for name in self._group_options}}
                for group in self._param_groups
            ]

        return state

    def load_state_dict(self, state: Mapping) -> None:
        """
        Restore optimizer state on the current parameter devices.

        Parameters
        ----------
        state : mapping
            State from the same optimizer type and parameter order.
        """
        self._prepare_state_dict(state)()

    def _prepare_state_dict(self, state: Mapping) -> Callable[[], None]:
        if not isinstance(state, Mapping) or state.get("type") != type(self).__name__:
            raise ValueError("Optimizer types must match.")

        settings = state.get("settings")

        if not isinstance(settings, Mapping) or settings.keys() != self._settings.keys():
            raise ValueError("Optimizer settings must match.")

        settings = {name: self._setting_value(name, settings[name]) for name in self._settings}
        groups = self._prepare_groups(state.get("groups", ()))
        parameters = list(self._tensors())
        saved = state.get("parameters")

        if not isinstance(saved, (list, tuple)) or len(saved) != len(parameters):
            raise ValueError("Optimizer parameter counts must match.")

        names = self._buffers + self._counters
        buffers = {name: {} for name in names}
        layouts = {}

        for i, (param, entry) in enumerate(zip(parameters, saved)):
            data = param.data

            if not isinstance(entry, Mapping):
                raise ValueError(f"Invalid optimizer state for parameter {i}.")

            shape = entry.get("shape")
            if (
                not isinstance(shape, (list, tuple))
                or tuple(shape) != data.shape
                or entry.get("dtype") != data.dtype.str
            ):
                raise ValueError(f"Optimizer parameter {i} has a different shape or dtype.")

            values = entry.get("state")

            if not isinstance(values, Mapping) or (values and set(values) != set(names)):
                raise ValueError(f"Invalid optimizer buffers for parameter {i}.")
            if not values:
                continue

            xp = get_xp(data)
            device, layout = _state_layout(data, xp)
            dtype = xp.promote_types(data.dtype, xp.float32)
            param_id = id(param)

            with device if device is not None else nullcontext():
                for name in self._buffers:
                    value = values[name]

                    if not isinstance(value, np.ndarray) or value.shape != data.shape or value.dtype != dtype:
                        raise ValueError(f"Invalid {name} buffer for parameter {i}.")

                    buffers[name][param_id] = xp.array(value, copy=True)

            for name in self._counters:
                buffers[name][param_id] = _state_number(name, values[name], int)

            layouts[param_id] = (ref(param), layout)

        def restore() -> None:
            for name, value in settings.items():
                setattr(self, name, value)

            for name, value in buffers.items():
                setattr(self, name, value)

            self._param_groups = groups
            self._layouts = layouts

        return restore

    def _prepare_groups(self, saved) -> list[dict]:
        if not isinstance(saved, (list, tuple)) or len(saved) != len(self._param_groups):
            raise ValueError("Optimizer parameter group counts must match.")

        groups = []

        for entry, group in zip(saved, self._param_groups):
            if not isinstance(entry, Mapping) or entry.get("size") != len(group["params"]):
                raise ValueError("Optimizer parameter group sizes must match.")

            settings = entry.get("settings")

            if not isinstance(settings, Mapping) or settings.keys() != set(self._group_options):
                raise ValueError("Optimizer parameter group settings must match.")

            options = {name: self._setting_value(name, settings[name]) for name in self._group_options}
            groups.append({"params": group["params"], **options})

        return groups

    @abstractmethod
    def step(self) -> None:
        """Update parameters with gradients."""
        raise NotImplementedError

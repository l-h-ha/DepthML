from abc import abstractmethod
from math import sqrt
from numbers import Integral

from depthtensor import Device, Shape, Tensor, subtract, uniform, zeros
from depthtensor._core.utils import _accumulate_operand_grad

from .base_layer import BaseLayer
from .linear import linear_op
from ..activations.common_activations import _sigmoid, _tanh
from ..utils import get_xp
from ..utils._grad import is_grad_enabled

###
###
###

_State = Tensor | tuple[Tensor, Tensor]

def _check_sample_shape(input_shape: Shape) -> None:
    if len(input_shape) != 2 or any(
        not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
        for size in input_shape
    ):
        raise ValueError("Recurrent sample shape must be (steps, features) with positive sizes.")

def _stack_steps(steps: list[Tensor]) -> Tensor:
    xp = get_xp(steps[0].data)
    data = xp.stack([step.data for step in steps], axis=1)
    parents = tuple((i, step) for i, step in enumerate(steps) if step.requires_grad)
    y = Tensor(data, device=steps[0].device, requires_grad=bool(parents) and is_grad_enabled())

    if not y.requires_grad:
        return y

    def grad_fn() -> None:
        if y.grad is None:
            y.zero_grad()

        for i, step in parents:
            if step.requires_grad:
                _accumulate_operand_grad(step, y.grad[:, i])

    y.prev = tuple(step for _, step in parents)
    y.grad_fn = grad_fn
    return y

class _Recurrent(BaseLayer):
    _gates = 1
    _state_size = 1

    def __init__(
        self,
        hidden_size: int,
        *,
        return_sequences: bool = True,
        name: str | None = None,
        training: bool = True,
    ) -> None:
        """
        Set the hidden width and output shape.

        Parameters
        ----------
        hidden_size : int
            Number of features in the hidden state.
        return_sequences : bool, optional
            Return all steps. False returns the last hidden state.
        name : str, optional
            Layer name. Defaults to the lowercase class name.
        training : bool, optional
            Initial training mode.
        """
        if not isinstance(hidden_size, Integral) or isinstance(hidden_size, bool) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer.")

        super().__init__(name=name or type(self).__name__.lower(), training=training)
        self.hidden_size = int(hidden_size)
        self.return_sequences = return_sequences
        self.weight_ih: Tensor | None = None
        self.weight_hh: Tensor | None = None
        self.bias_ih: Tensor | None = None
        self.bias_hh: Tensor | None = None

    def build(self, input_shape: Shape, device: Device = "cpu", **kwargs) -> None:
        """
        Create the input and recurrent weights and biases.

        Parameters
        ----------
        input_shape : Shape
            Sample shape (steps, features).
        device : Device, optional
            Parameter device.
        """
        _check_sample_shape(input_shape)

        width = self._gates * self.hidden_size
        bound = 1 / sqrt(self.hidden_size)

        self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh = (
            uniform(-bound, bound, shape, device=device, requires_grad=True)
            for shape in ((input_shape[-1], width), (self.hidden_size, width), (width,), (width,))
        )

        self.built = True

    def compute_output_shape(self, input_shape: Shape, **kwargs) -> Shape:
        """Return the output sample shape."""
        _check_sample_shape(input_shape)

        if self.weight_ih is not None and input_shape[-1] != self.weight_ih.shape[0]:
            raise ValueError("Input features must match the recurrent weights.")

        return (input_shape[0], self.hidden_size) if self.return_sequences else (self.hidden_size,)

    def _initial_state(self, x: Tensor, state: _State | None) -> tuple[Tensor, ...]:
        shape = (x.shape[0], self.hidden_size)

        if state is None:
            return tuple(zeros(shape, dtype=x.dtype, device=x.device) for _ in range(self._state_size))

        if self._state_size == 1 and isinstance(state, Tensor):
            states = (state,)
        elif self._state_size == 2 and isinstance(state, tuple) and len(state) == 2:
            states = state
        else:
            expected = "a Tensor" if self._state_size == 1 else "a (hidden, cell) pair"
            raise TypeError(f"state must be {expected}.")

        for value in states:
            if not isinstance(value, Tensor):
                raise TypeError("State values must be Tensors.")
            if value.shape != shape:
                raise ValueError(f"State tensors must have shape {shape}.")
            if value.device != x.device:
                raise ValueError("State tensors must be on the input device.")
            if value.dtype.kind != "f":
                raise TypeError("State tensors must be floating-point.")

        return states

    def __call__(
        self, X: Tensor, state: _State | None = None, *, return_state: bool = False, **kwargs
    ) -> Tensor | tuple[Tensor, _State]:
        """
        Run the recurrence over the input steps.

        Parameters
        ----------
        X : Tensor
            Floating-point input of shape (batch, steps, features).
        state : Tensor or tuple of Tensor, optional
            Hidden state for RNN and GRU. LSTM takes a (hidden, cell) pair.
            Each tensor has shape (batch, hidden_size). Defaults to zeros.
        return_state : bool, optional
            Include the final state with the output.
        Returns
        -------
        Tensor or tuple
            Output of shape (batch, steps, hidden_size), or (batch, hidden_size)
            when return_sequences is False. If requested, also return the final state.
        """
        if self.weight_ih is None or self.weight_hh is None:
            raise AttributeError(f"Build {type(self).__name__} before calling it.")

        self.compute_output_shape(X.shape[1:])

        if X.device != self.weight_ih.device:
            raise ValueError("Input must be on the recurrent layer device.")

        if X.dtype.kind != "f":
            raise TypeError("Recurrent input must be floating-point.")

        current = self._initial_state(X, state)
        projected = linear_op(X, self.weight_ih, self.bias_ih)
        outputs = []

        for i in range(X.shape[1]):
            hidden = linear_op(current[0], self.weight_hh, self.bias_hh)
            current = self._step(projected[:, i], hidden, current)

            if self.return_sequences:
                outputs.append(current[0])

        output = _stack_steps(outputs) if self.return_sequences else current[0]

        if return_state:
            return output, (current[0], current[1]) if self._state_size == 2 else current[0]

        return output

    def _split_gates(self, x: Tensor) -> tuple[Tensor, ...]:
        n = self.hidden_size
        return tuple(x[:, i*n:(i + 1)*n] for i in range(self._gates))

    @abstractmethod
    def _step(self, x: Tensor, hidden: Tensor, state: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        raise NotImplementedError

class RNN(_Recurrent):
    """Run a single recurrent layer with tanh activation."""

    def _step(self, x: Tensor, hidden: Tensor, state: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return (_tanh(x + hidden),)

class GRU(_Recurrent):
    """Run a single gated recurrent layer."""
    _gates = 3

    def _step(self, x: Tensor, hidden: Tensor, state: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        xr, xz, xn = self._split_gates(x)
        hr, hz, hn = self._split_gates(hidden)

        reset = _sigmoid(xr + hr)
        update = _sigmoid(xz + hz)
        candidate = _tanh(xn + reset*hn)
        blend = subtract(1, update, dtype=update.dtype)
        return (blend*candidate + update*state[0],)

class LSTM(_Recurrent):
    """Run a single recurrent layer with a separate cell state."""
    _gates = 4
    _state_size = 2

    def _step(self, x: Tensor, hidden: Tensor, state: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        i, f, g, o = self._split_gates(x + hidden)
        cell = _sigmoid(f)*state[1] + _sigmoid(i)*_tanh(g)
        return _sigmoid(o)*_tanh(cell), cell

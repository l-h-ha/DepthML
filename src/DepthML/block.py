from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from inspect import getattr_static
from numbers import Integral
from types import MemberDescriptorType
from typing import Any, Iterator

import numpy as np
from depthtensor import Tensor, Shape, Device

###
###
###

_training_modes: ContextVar[tuple[tuple[Block, bool], ...]] = ContextVar(
    "depthml_training_modes", default=()
)
_parameter_blocks: ContextVar[set[int] | None] = ContextVar("depthml_parameter_blocks", default=None)
_checkpoint_parameters: ContextVar[set[int] | None] = ContextVar("depthml_checkpoint_parameters", default=None)
_build_states: ContextVar[list[tuple[Block, dict[str, Any]]] | None] = ContextVar(
    "depthml_build_states", default=None
)

def _members(
    container: Mapping | list | tuple, seen: set[int]
) -> Iterator[tuple[object, Tensor | Block]]:
    if id(container) in seen:
        return

    seen.add(id(container))
    entries = container.items() if isinstance(container, Mapping) else ((None, item) for item in container)

    for name, item in entries:
        if isinstance(item, (Tensor, Block)):
            yield name, item
        elif isinstance(item, (Mapping, list, tuple)):
            yield from _members(item, seen)

def _state_name(key: object) -> str | None:
    if isinstance(key, str):
        return key.replace("%", "%25").replace(".", "%2E")

    if isinstance(key, Integral):
        return f"%i{int(key)}"

    return None

def _state_members(
    value: Mapping | list | tuple,
    path: tuple[str | None, ...],
    seen: set[int],
    *,
    skip: Callable[[tuple[str | None, ...], Mapping | list | tuple], bool] | None = None,
) -> Iterator[tuple[tuple[str | None, ...], Tensor | Block | Mapping | list | tuple]]:
    if id(value) in seen or (skip is not None and skip(path, value)):
        return

    seen = seen | {id(value)}

    if isinstance(value, Mapping):
        items = [(_state_name(key), item) for key, item in value.items()]
        items.sort(key=lambda pair: (pair[0] is None, pair[0] or ""))
    else:
        items = ((str(i), item) for i, item in enumerate(value))

    for name, item in items:
        item_path = (*path, name)

        if isinstance(item, (Block, Tensor)):
            yield item_path, item
        elif isinstance(item, (Mapping, list, tuple)):
            yield item_path, item
            yield from _state_members(item, item_path, seen, skip=skip)

def _ordered_members(block: Block, *, unique: bool = False) -> list[tuple[tuple[str | None, ...], Tensor | Block]]:
    attrs = vars(block)
    members_at_build = attrs.get("_built_members", ())

    def rank(path):
        if path in members_at_build:
            return 0

        if any(path[:i] in members_at_build for i in range(1, len(path))):
            return 1

        return 2

    seen = set()
    named = set()

    def repeated(path, container):
        priority = rank(path)
        key = (id(container), priority)

        if key not in seen:
            seen.add(key)
            return False

        # A built alias can give a module an earlier path.
        return priority > 0 or all(
            id(item) in named for _, item in _members(container, set()) if isinstance(item, Block)
        )

    members = []

    for path, item in _state_members(attrs, (), set(), skip=repeated if unique else None):
        if isinstance(item, (Tensor, Block)):
            members.append((path, item))
            if unique and isinstance(item, Block) and rank(path) == 0:
                named.add(id(item))

    return sorted(members, key=lambda entry: 0 if isinstance(entry[1], Tensor) else rank(entry[0]))

def _check_state_writes(writes) -> None:
    def write(target, value, storage, offset):
        dtype = np.dtype((np.void, target.itemsize))
        view = np.ndarray(target.shape, dtype, storage, offset, target.strides)
        expected = value.tobytes()
        view[...] = np.frombuffer(expected, dtype=dtype).reshape(target.shape)
        return view, expected

    spans = []

    for name, target, value in writes:
        if not target.size or not target.itemsize:
            continue

        cpu = isinstance(target, np.ndarray)
        device = -1 if cpu else target.device.id
        address = target.ctypes.data if cpu else target.data.ptr
        offsets = [(length - 1) * stride for length, stride in zip(target.shape, target.strides)]
        start = address + sum(min(offset, 0) for offset in offsets)
        end = address + sum(max(offset, 0) for offset in offsets) + target.itemsize

        if not target.flags.c_contiguous and not target.flags.f_contiguous:
            axes = sorted((abs(stride), length) for length, stride in zip(target.shape, target.strides) if length > 1)
            extent = target.itemsize
            for stride, length in axes:
                if stride < extent:
                    storage = np.empty(end - start, dtype=np.uint8)
                    view, expected = write(target, value, storage, address - start)
                    if view.tobytes() != expected:
                        raise ValueError(f"{name} has conflicting values for shared storage.")
                    break

                extent += (length - 1) * stride

        spans.append((device, start, end, address, name, target, value))

    active = []

    for span in sorted(spans, key=lambda item: item[:2]):
        device, start, end, address, name, target, value = span
        active = [other for other in active if other[0] == device and other[2] > start]
        for _, left, right, pointer, other_name, other, other_value in active:
            # Check both writes using the target arrays' offsets and strides.
            storage = np.empty(max(right, end) - left, dtype=np.uint8)
            first, first_bytes = write(other, other_value, storage, pointer - left)
            second, second_bytes = write(target, value, storage, address - left)
            if first.tobytes() != first_bytes or second.tobytes() != second_bytes:
                raise ValueError(f"{other_name} and {name} have conflicting values for shared storage.")

        active.append(span)

###
###
###

class Block(ABC):
    """
    Base class for layers and models.

    Notes
    -----
    Call `build` before using a block that allocates parameters.
    """

    _buffer_names: tuple[str, ...] = ()

    def __init__(self, name: str | None = None, training: bool = True) -> None:
        """
        Set the block name and training mode.

        Parameters
        ----------
        name : str, optional
            Defaults to the class name.
        training : bool, optional
            Whether training is enabled.
        """
        super().__init__()
        self.name = name or self.__class__.__name__
        self.training = training
        self.built = False

    @property
    def built(self) -> bool:
        """Return whether the block has been built."""
        return self.__dict__["built"]

    @built.setter
    def built(self, built: bool) -> None:
        self._set_built(built)

    def _set_built(self, built: bool) -> None:
        if built and "_built_parameters" not in vars(self):
            members = list(_state_members(vars(self), (), set()))
            self._built_parameters = {
                path for path, item in members
                if isinstance(item, Tensor) and not item.prev and item.grad_fn is None
            }
            self._built_members = {path for path, item in members if not isinstance(item, Tensor)}

        self.__dict__["built"] = built

    @property
    def training(self) -> bool:
        """Return the training mode for this call."""
        modes = _training_modes.get()

        for block, mode in reversed(modes):
            if block is self:
                return mode

        for block, mode in reversed(modes):
            if block._contains(self):
                return mode

        return self.__dict__["training"]

    @training.setter
    def training(self, mode: bool) -> None:
        self.__dict__["training"] = mode

    def train(self, mode: bool = True) -> Block:
        """
        Set the training mode of this block and its children.

        Parameters
        ----------
        mode : bool, optional
            True for training, False for evaluation.

        Returns
        -------
        Block
            This block.
        """
        if not isinstance(mode, bool):
            raise ValueError("Training mode must be a boolean.")

        for block in self._modules():
            block.training = mode

        return self

    def eval(self) -> Block:
        """Set evaluation mode on this block and its children, then return this block."""
        return self.train(False)

    def named_modules(self) -> Iterator[tuple[str, Block]]:
        """
        Yield each block once by path.

        Yields
        ------
        tuple[str, Block]
            Module path and block. The root path is empty.
        """
        for path, block in self._module_paths():
            if None in path:
                raise TypeError("Module paths need string or integer keys.")

            yield ".".join(path), block

    def _module_paths(self) -> Iterator[tuple[tuple[str | None, ...], Block]]:
        blocks = [((), self)]
        seen = set()

        while blocks:
            path, block = blocks.pop()

            if id(block) in seen:
                continue

            seen.add(id(block))
            yield path, block

            blocks.extend(
                ((*path, *name), item) for name, item in reversed(_ordered_members(block, unique=True))
                if isinstance(item, Block)
            )

    def _modules(self) -> Iterator[Block]:
        blocks = [self]
        seen = set()
        containers = set()

        while blocks:
            block = blocks.pop()

            if id(block) in seen:
                continue

            seen.add(id(block))
            yield block
            blocks.extend(item for _, item in _members(vars(block), containers) if isinstance(item, Block))

    def _contains(self, target: Block) -> bool:
        return any(block is target for block in self._modules())

    @contextmanager
    def _training_mode(self, mode: bool) -> Iterator[None]:
        token = _training_modes.set((*_training_modes.get(), (self, mode)))

        try:
            yield
        finally:
            _training_modes.reset(token)

    def _call_with_training(self, mode: bool, /, *args: Any, **kwargs: Any) -> Any:
        with self._training_mode(mode):
            return self(*args, **kwargs)

    ###
    ###
    ###

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Run the forward pass.
        """
        return self.call(*args, **kwargs)

    @abstractmethod
    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        """
        Allocate state and parameters.

        Parameters
        ----------
        input_shape : Shape
            Input shape, excluding the batch dimension.
        device : Device
            Device for parameters and state.
        """
        raise NotImplementedError

    @abstractmethod
    def compute_output_shape(self, input_shape: Shape, **kwargs: Any) -> Shape:
        """
        Return the output shape for the given input shape.
        """
        raise NotImplementedError

    ###
    ###
    ###

    def parameters(self) -> Iterator[tuple[str, Tensor]]:
        """
        Yield each trainable parameter once.

        Yields
        ------
        tuple[str, Tensor]
            Name and tensor pairs from this block and its children.
        """
        blocks = _parameter_blocks.get()

        if blocks is None:
            blocks = set()

        if id(self) in blocks:
            return

        tensors = set()
        selected = _checkpoint_parameters.get()

        for name, value in self._parameters(blocks):
            key = id(value)

            if not value.requires_grad or key in tensors or (selected is not None and key not in selected):
                continue

            tensors.add(key)
            yield name, value

    def named_buffers(self) -> Iterator[tuple[str, Tensor]]:
        """
        Yield each buffer once by path.

        Yields
        ------
        tuple[str, Tensor]
            Path and tensor pairs for registered buffers.
        """
        seen = set()

        for path, block in self._module_paths():
            names = set(block._buffer_names).union(vars(block).get("_registered_buffers", ()))

            for name in sorted(names):
                tensor = getattr(block, name, None)

                if not isinstance(tensor, Tensor) or id(tensor) in seen:
                    continue

                if None in path:
                    raise TypeError("Buffer paths need string or integer keys.")

                seen.add(id(tensor))
                yield ".".join((*path, _state_name(name))), tensor

    def register_parameter(self, name: str, tensor: Tensor) -> None:
        """
        Register a trainable tensor as an attribute and save it in checkpoints.

        Parameters
        ----------
        name : str
            Attribute name.
        tensor : Tensor
            Leaf tensor with gradient tracking.
        """
        self._register_tensor(name, tensor, parameter=True)

    def register_buffer(self, name: str, tensor: Tensor) -> None:
        """
        Store a tensor as an attribute and include it in checkpoints.

        Parameters
        ----------
        name : str
            Attribute name.
        tensor : Tensor
            Leaf tensor without gradient tracking.
        """
        self._register_tensor(name, tensor, parameter=False)

    def _register_tensor(self, name: str, tensor: Tensor, *, parameter: bool) -> None:
        kind = "Parameter" if parameter else "Buffer"
        reserved = {
            "_built_layout", "_built_members", "_built_parameters", "_input_shape",
            "_registered_buffers", "_registered_parameters",
        }
        if not isinstance(name, str) or not name.isidentifier() or name in reserved:
            raise ValueError(f"{kind} name must be an available attribute name.")

        declared = getattr_static(type(self), name, None)

        if declared is not None and not isinstance(declared, MemberDescriptorType):
            raise ValueError(f"{kind} name must be an available attribute name.")

        if parameter and name in self._buffer_names:
            raise ValueError(f"{name} is a declared buffer.")

        current = getattr(self, name, None)

        if current is not None and not isinstance(current, Tensor):
            raise ValueError(f"{name} is already in use.")

        if not isinstance(tensor, Tensor) or tensor.requires_grad != parameter or tensor.prev or tensor.grad_fn is not None:
            tracking = "with" if parameter else "without"
            raise TypeError(f"{kind} must be a leaf tensor {tracking} gradient tracking.")

        registry, other = ("_registered_parameters", "_registered_buffers") if parameter else (
            "_registered_buffers", "_registered_parameters"
        )
        names = getattr(self, registry, frozenset()) | {name}
        previous = getattr(self, other, frozenset())
        setattr(self, name, tensor)
        setattr(self, registry, names)

        if name in previous:
            setattr(self, other, previous - {name})

    ###
    ###
    ###

    def state_dict(self) -> dict[str, np.ndarray]:
        """
        Copy weights and buffers to NumPy arrays.

        Returns
        -------
        dict[str, numpy.ndarray]
            Leaf tensor data by path. Shared tensors are saved once.

        Notes
        -----
        Use `register_parameter` or `register_buffer` for new tensor attributes
        added after the first build. Registered names take priority over aliases.
        """
        state = {}

        for name, tensor in self._state_tensors().items():
            data = tensor.data
            state[name] = data.copy() if tensor.device == "cpu" else data.get()

        return state

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        """
        Restore the weights and buffers of a built block.

        Parameters
        ----------
        state : mapping of str to numpy.ndarray
            Values from `state_dict`. Keys, shapes, and dtypes must match.

        Notes
        -----
        Tensors stay on their devices. Floating buffers can adopt the saved
        dtype, as BatchNormalization statistics can change dtype in training.
        """
        restore = self._prepare_state_dict(state)
        restore()

    def _state_tensors(self, *, require_built: bool = True) -> dict[str, Tensor]:
        if require_built and not self.built:
            raise ValueError("Build the block before saving or loading its state.")

        state = {}
        blocks = set()
        tensors = set()
        overrides = []

        def add(path, tensor):
            if id(tensor) in tensors or tensor.prev or tensor.grad_fn is not None:
                return

            if None in path:
                raise TypeError("State dictionaries need string or integer keys for tensors and blocks.")

            name = ".".join(path)

            if name in state:
                raise ValueError(f"State key {name} is used by more than one tensor.")

            state[name] = tensor
            tensors.add(id(tensor))

        def visit(block, prefix):
            if id(block) in blocks:
                return

            blocks.add(id(block))
            attrs = vars(block)
            paths = attrs.get("_built_parameters")
            registered = (
                *block._buffer_names, *attrs.get("_registered_buffers", ()),
                *attrs.get("_registered_parameters", ()),
            )
            for name in sorted(set(registered)):
                tensor = getattr(block, name, None)
                if isinstance(tensor, Tensor):
                    add((*prefix, _state_name(name)), tensor)

            for path, item in _ordered_members(block):
                if isinstance(item, Block):
                    visit(item, (*prefix, *path))
                elif (item.requires_grad if paths is None else path in paths):
                    add((*prefix, *path), item)

            if (require_built or block.built) and getattr(block.parameters, "__func__", None) is not Block.parameters:
                overrides.append((prefix, block))

        visit(self, ())

        for prefix, block in overrides:
            for name, tensor in block._call_parameters(blocks - {id(block)}, selected=tensors):
                add((*prefix, _state_name(name)), tensor)

        return state

    def _state_aliases(
        self, names: Iterable[str], tensors: dict[str, Tensor] | None = None
    ) -> dict[str, str]:
        if tensors is None:
            tensors = self._state_tensors()

        canonical = {id(tensor): name for name, tensor in tensors.items()}

        aliases = {}

        for name in names:
            if not isinstance(name, str) or name in tensors:
                continue

            item = self
            for part in name.split("."):
                if isinstance(item, Block):
                    item = vars(item)
                if isinstance(item, Mapping):
                    item = next((value for key, value in item.items() if _state_name(key) == part), None)
                elif isinstance(item, (list, tuple)):
                    item = next((value for i, value in enumerate(item) if str(i) == part), None)
                else:
                    break
            else:
                if id(item) in canonical:
                    aliases[name] = canonical[id(item)]

        return aliases

    def _prepare_state_dict(self, state: Mapping[str, np.ndarray]) -> Callable[[], None]:
        tensors = self._state_tensors()

        if not isinstance(state, Mapping) or any(not isinstance(key, str) for key in state):
            raise TypeError("State must map string keys to NumPy arrays.")

        extra_keys = state.keys() - tensors.keys()
        aliases = self._state_aliases(extra_keys, tensors) if extra_keys else {}

        if aliases:
            normalized = {}
            for name, value in state.items():
                name = aliases.get(name, name)
                if name in normalized:
                    raise ValueError(f"State supplies {name} more than once.")

                normalized[name] = value

            state = normalized

        missing = sorted(tensors.keys() - state.keys())
        extra = sorted(state.keys() - tensors.keys())
        if missing or extra:
            raise ValueError(f"State keys differ (missing {missing}, extra {extra}).")

        copies = []
        writes = []
        for name, tensor in tensors.items():
            value = state[name]
            data = tensor.data
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} must be a NumPy array.")
            if value.shape != data.shape:
                raise ValueError(f"{name} must have shape {data.shape}.")

            changed_dtype = value.dtype != data.dtype
            float_buffer = not tensor.requires_grad and value.dtype.kind == data.dtype.kind == "f"
            if changed_dtype and not float_buffer:
                raise ValueError(f"{name} must have dtype {data.dtype}.")

            if tensor.device == "cpu":
                if not changed_dtype and not data.flags.writeable:
                    raise ValueError(f"{name} must be writable.")
                copy = np.array(value, copy=True)
            else:
                with data.device:
                    copy = Tensor(value, device=tensor.device).data

            copies.append((tensor, data, copy, changed_dtype))
            if not changed_dtype:
                writes.append((name, data, value))

        _check_state_writes(writes)

        def restore() -> None:
            for tensor, data, copy, changed_dtype in copies:
                with data.device if tensor.device == "cuda" else nullcontext():
                    if changed_dtype:
                        tensor.data = copy
                    else:
                        data[...] = copy
                        tensor.data = data

        return restore

    def _parameters(self, blocks: set[int]) -> Iterator[tuple[str, Tensor]]:
        blocks.add(id(self))

        attrs = vars(self)
        for name, item in _members(attrs, set()):
            if isinstance(item, Tensor):
                yield (name if isinstance(name, str) else item.name), item
            elif id(item) not in blocks:
                parameters = item.parameters
                if getattr(parameters, "__func__", None) is Block.parameters:
                    yield from item._parameters(blocks)
                else:
                    yield from item._call_parameters(blocks)
                    blocks.add(id(item))

        registered = (*attrs.get("_registered_buffers", ()), *attrs.get("_registered_parameters", ()))

        for name in sorted(set(registered) - attrs.keys()):
            tensor = getattr(self, name, None)
            if isinstance(tensor, Tensor):
                yield name, tensor

    def _call_parameters(
        self, blocks: set[int], *, selected: set[int] | None = None
    ) -> Iterator[tuple[str, Tensor]]:
        # An override may call super().parameters().
        context = copy_context()
        context.run(_parameter_blocks.set, blocks)
        if selected is not None:
            context.run(_checkpoint_parameters.set, selected)

        pairs = context.run(iter, context.run(self.parameters))

        while (pair := context.run(next, pairs, None)) is not None:
            yield pair

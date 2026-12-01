from __future__ import annotations
from typing import Any

from depthtensor import Tensor, Shape, Device
from .base_model import BaseModel
from ..block import Block, _build_states

###
###
###

class Sequential(BaseModel):
    """Run layers in order."""

    def __init__(
        self,
        *layers: Block,
        name: str = "sequential",
        device: Device = "cpu",
        training: bool = True,
    ) -> None:
        """
        Set the layer order, device, and training mode.

        Parameters
        ----------
        *layers : Block
            Layers in forward order.
        name : str, optional
            Model name.
        device : Device, optional
            Device for parameters and state.
        training : bool, optional
            Whether training is enabled.
        """
        super().__init__(name=name, training=training)
        self.layers = list(layers)
        self.device = device

    @property
    def built(self) -> bool:
        """Return whether the model and its layers are built."""
        if not self.__dict__["built"] or not all(layer.built for layer in self.layers):
            return False

        layout = getattr(self, "_built_layout", None)
        return layout is None or layout == self._layer_layout()

    @built.setter
    def built(self, built: bool) -> None:
        if built:
            self._built_layout = self._layer_layout()

        self._set_built(built)

    def _layer_layout(self) -> tuple:
        return tuple(
            layer._layer_layout() if isinstance(layer, Sequential) else None
            for layer in self.layers
        )

    ###
    ###
    ###

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Run each layer in the model's training mode.

        Parameters
        ----------
        X : Tensor
            Model input.
        **kwargs : Any
            Arguments passed to every layer.

        Returns
        -------
        Tensor
            Output from the last layer, or X if the model is empty.
        """
        training = self.training
        for layer in self.layers:
            X = layer._call_with_training(training, X, **kwargs)

        return X

    def build(
        self,
        input_shape: Shape,
        device: Device | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Build each layer using the previous layer's output shape.

        Parameters
        ----------
        input_shape : Shape
            Input shape, excluding the batch dimension.
        device : Device, optional
            Override the model device.

        Notes
        -----
        Built layers keep their parameters and device. A failed build restores layer attributes.
        """
        if device is None:
            device = self.device

        build_shape = tuple(input_shape)
        states = _build_states.get()
        token = None
        if states is None:
            states = []
            token = _build_states.set(states)

        start = len(states)
        states.append((self, vars(self).copy()))

        try:
            for layer in self.layers:
                if not layer.built:
                    states.append((layer, vars(layer).copy()))
                    layer.build(input_shape, device=device)
                elif any(tensor.device != device for _, tensor in layer._parameters(set())):
                    raise ValueError(f"{layer.name} was built on a different device.")

                input_shape = layer.compute_output_shape(input_shape)

            self.device = device
            self._input_shape = build_shape
            self.built = True
        except BaseException:
            for layer, state in reversed(states[start:]):
                vars(layer).clear()
                vars(layer).update(state)

            del states[start:]
            raise
        finally:
            if token is not None:
                _build_states.reset(token)

    def compute_output_shape(
        self, input_shape: Shape, **kwargs: Any
    ) -> tuple[int, ...]:
        """Return the output shape for the given input shape."""
        for layer in self.layers:
            input_shape = layer.compute_output_shape(input_shape)
        return input_shape

    ###
    ###
    ###

    def add(self, layer: Block) -> None:
        """Append a layer and mark the model for building."""
        self.layers.append(layer)
        self.built = False

    def __len__(self) -> int:
        """Return the number of layers."""
        return len(self.layers)

    def __getitem__(self, idx: int | slice) -> Sequential | Block:
        """Return a layer by index or a model that shares the sliced layers."""
        if isinstance(idx, slice):
            model = Sequential(
                *self.layers[idx], name=self.name, device=self.device, training=self.training
            )
            model.built = all(layer.built for layer in model.layers) if model.layers else self.built

            return model

        return self.layers[idx]

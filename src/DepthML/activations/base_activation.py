from typing import Any
from ..layers import BaseLayer
from ..typing import tensor_types

class BaseActivation(BaseLayer):
    """
    Base class for parameterless activations.

    Parameters
    ----------
    name : str, optional
        Layer name.
    """

    def __init__(self, name: str = "activation") -> None:
        super().__init__(name=name)
        self.built = True

    def build(
        self, input_shape: tuple[int, ...], device: tensor_types.Device, **kwargs: Any
    ) -> None:
        """
        Leave the activation ready to use.
        """
        pass

    def compute_output_shape(
        self, input_shape: tuple[int, ...], **kwargs: Any
    ) -> tuple[int, ...]:
        """
        Return the input shape.
        """
        return input_shape

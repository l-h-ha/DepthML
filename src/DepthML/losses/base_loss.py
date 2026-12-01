from typing import Any

from ..block import Block
from ..typing import tensor_types

class BaseLoss(Block):
    """
    Base class for loss functions.

    Parameters
    ----------
    name : str, optional
        Loss name.
    training : bool, optional
        Training mode.
    """

    def __init__(self, name: str = "loss", training: bool = True) -> None:
        super().__init__(name=name, training=training)

    def build(
        self,
        input_shape: tuple[int, ...],
        device: tensor_types.Device = "cpu",
        **kwargs: Any,
    ) -> None:
        """
        Leave the loss ready to use.
        """
        pass

    def compute_output_shape(
        self, input_shape: tuple[int, ...], **kwargs: Any
    ) -> tuple[int, ...]:
        """
        Return the scalar shape for a reduced loss.
        """
        return ()

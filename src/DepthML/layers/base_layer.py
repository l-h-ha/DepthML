from ..block import Block

class BaseLayer(Block):
    """
    Base class for layers.

    Parameters
    ----------
    name : str, optional
        Layer name.
    training : bool, optional
        Initial training mode.
    """

    def __init__(self, name: str = "base_layer", training: bool = True) -> None:
        super().__init__(name=name, training=training)

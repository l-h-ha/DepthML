from enum import Enum

class Reduction(Enum):
    """Reduction modes for loss functions."""

    SUM = "sum"
    MEAN = "mean"
    NONE = "none"

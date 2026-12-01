from collections.abc import Iterator
from numbers import Integral

import numpy as np
from depthtensor import Device, Tensor, TensorLike

from .get_xp import get_xp

###
###
###

def batches(
    *arrays: TensorLike,
    batch_size: int,
    shuffle: bool = False,
    device: Device | None = None,
    drop_last: bool = False,
    seed: int | None = None,
) -> Iterator[tuple[Tensor, ...]]:
    """
    Yield aligned batches of tensors.

    Parameters
    ----------
    *arrays : TensorLike
        Inputs with the same number of rows.
    batch_size : int
        Maximum rows in each batch.
    shuffle : bool, optional
        Shuffle rows together across inputs.
    device : Device or None, optional
        Device for each batch. None keeps the input devices.
    drop_last : bool, optional
        Skip the last batch if it is short.
    seed : int or None, optional
        Seed for the shuffle.

    Yields
    ------
    tuple of Tensor
        Detached tensors in input order. Unshuffled batches may share input storage.
    """
    if not arrays:
        raise ValueError("Pass at least one array.")

    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    batch_size = int(batch_size)
    data = tuple(array.data if isinstance(array, Tensor) else array for array in arrays)
    data = tuple(np.asarray(array) if get_xp(array) is np else array for array in data)

    if any(array.ndim == 0 for array in data):
        raise ValueError("Each array must have a batch axis.")

    size = data[0].shape[0]

    if any(array.shape[0] != size for array in data):
        raise ValueError("Arrays must have the same number of rows.")

    if device is not None and (not isinstance(device, str) or device not in ("cpu", "cuda")):
        raise ValueError("device must be 'cpu' or 'cuda'.")

    order = np.random.default_rng(seed).permutation(size) if shuffle else None
    stop = size - (size % batch_size) if drop_last else size

    for start in range(0, stop, batch_size):
        rows = slice(start, start + batch_size)
        index = order[rows] if order is not None else rows
        yield tuple(Tensor(array[index], device=device) for array in data)

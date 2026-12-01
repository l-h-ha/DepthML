from collections.abc import Iterable, Mapping
from contextlib import nullcontext

import numpy as np
from depthtensor import Device, Tensor, TensorLike
from depthtensor._core.utils import to_tensordata
from depthtensor.typing import ScalarLike

from ..utils import get_xp

###
###
###

def _sample_arrays(samples):
    arrays = [to_tensordata(sample) for sample in samples]
    devices = {None if isinstance(array, np.ndarray) else array.device.id for array in arrays}
    if len(devices) != 1:
        raise ValueError("Samples in each batch field must share a device.")

    return arrays

def _collate(samples, device):
    first = samples[0]
    if isinstance(first, tuple):
        if any(not isinstance(sample, tuple) or len(sample) != len(first) for sample in samples):
            raise ValueError("Sample tuples must have the same length.")

        return tuple(_collate(column, device) for column in zip(*samples))

    if isinstance(first, Mapping):
        if any(not isinstance(sample, Mapping) or sample.keys() != first.keys() for sample in samples):
            raise ValueError("Sample mappings must have the same keys.")

        return {key: _collate([sample[key] for sample in samples], device) for key in first}

    arrays = _sample_arrays(samples)
    xp = get_xp(arrays[0])
    with arrays[0].device if xp is not np else nullcontext():
        data = xp.stack(arrays)

    return Tensor(data, device=device)

def _move_batch(batch, device):
    if isinstance(batch, Tensor):
        return batch if batch.device == device else Tensor(batch, device=device)

    if isinstance(batch, np.ndarray) or get_xp(batch) is not np:
        return Tensor(batch, device=device)

    if isinstance(batch, Mapping):
        return {key: _move_batch(value, device) for key, value in batch.items()}

    if isinstance(batch, tuple):
        return tuple(_move_batch(value, device) for value in batch)

    if isinstance(batch, list):
        return [_move_batch(value, device) for value in batch]

    return batch

###
###
###

def pad_sequence(
    sequences: Iterable[TensorLike],
    *,
    padding_value: ScalarLike = 0,
    device: Device | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Pad sequences to the longest length in the batch.

    Parameters
    ----------
    sequences : iterable of TensorLike
        Sequences with the same trailing shape and device.
    padding_value : scalar, optional
        Value for the padded entries, cast to the batch dtype.
    device : Device or None, optional
        Device for the output. None keeps the input device.

    Returns
    -------
    padded : Tensor
        Detached batch of shape (batch, length, ...).
    padding_mask : Tensor
        Boolean tensor of shape (batch, length). True marks padding.
    """
    samples = list(sequences)
    if not samples:
        raise ValueError("Pass at least one sequence.")

    arrays = _sample_arrays(samples)
    trailing = arrays[0].shape[1:]
    if any(array.ndim == 0 or array.shape[1:] != trailing for array in arrays):
        raise ValueError("Sequences must have a length axis and the same trailing shape.")

    lengths = [len(array) for array in arrays]
    size = max(lengths)

    # An empty Python sequence has no element dtype.
    dtypes = [
        array.dtype for sample, array in zip(samples, arrays)
        if len(array) or not isinstance(sample, (list, tuple))
    ]
    dtype = np.result_type(*dtypes) if dtypes else arrays[0].dtype
    xp = get_xp(arrays[0])

    with arrays[0].device if xp is not np else nullcontext():
        data = xp.full((len(arrays), size, *trailing), padding_value, dtype=dtype)
        mask = xp.arange(size) >= xp.asarray(lengths)[:, None]
        for i, (array, length) in enumerate(zip(arrays, lengths)):
            data[i, :length] = array

    return Tensor(data, device=device), Tensor(mask, device=device)

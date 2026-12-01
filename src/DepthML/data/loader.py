from collections.abc import Callable, Iterator
from numbers import Integral
from typing import Any, Protocol

import numpy as np
from depthtensor import Device, Tensor, TensorLike
from depthtensor._core.utils import to_tensordata

from .batching import _collate, _move_batch

###
###
###

class _Dataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, i: int) -> Any: ...

class TensorDataset:
    """
    Read aligned rows from tensors or arrays.

    Parameters
    ----------
    *arrays : TensorLike
        Arrays with the same number of rows.

    Notes
    -----
    Rows are returned as tuples of detached tensors and may share the arrays' storage.
    """
    def __init__(self, *arrays: TensorLike) -> None:
        if not arrays:
            raise ValueError("Pass at least one array.")

        self.arrays = tuple(to_tensordata(array) for array in arrays)
        if any(array.ndim == 0 for array in self.arrays):
            raise ValueError("Each array must have a batch axis.")

        if any(len(array) != len(self.arrays[0]) for array in self.arrays):
            raise ValueError("Arrays must have the same number of rows.")

    def __len__(self) -> int:
        return len(self.arrays[0])

    def __getitem__(self, i: int) -> tuple[Tensor, ...]:
        return tuple(Tensor(array[i]) for array in self.arrays)

class DataLoader:
    """
    Read samples as needed and combine them into batches.

    Parameters
    ----------
    dataset : dataset
        Object with len and integer indexing.
    batch_size : int, optional
        Maximum samples per batch.
    shuffle : bool, optional
        Shuffle the sample order on each pass.
    drop_last : bool, optional
        Skip the last batch if it is short.
    seed : int or None, optional
        Seed for reproducible shuffle orders.
    device : Device or None, optional
        Move batch tensors and arrays to this device.
    collate_fn : callable or None, optional
        Combine a list of samples. By default, stack each field of tuples and
        mappings, and stack any remaining values as tensors.
    """
    def __init__(
        self,
        dataset: _Dataset,
        batch_size: int = 1,
        *,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
        device: Device | None = None,
        collate_fn: Callable[[list], Any] | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")

        if device is not None and (not isinstance(device, str) or device not in ("cpu", "cuda")):
            raise ValueError("device must be either 'cpu' or 'cuda'.")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.device = device
        self.collate_fn = collate_fn
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        count, remainder = divmod(len(self.dataset), self.batch_size)
        return count if self.drop_last or not remainder else count + 1

    def __iter__(self) -> Iterator[Any]:
        size = len(self.dataset)
        stop = size - size % self.batch_size if self.drop_last else size
        order = self._rng.permutation(size) if self.shuffle else range(size)

        for start in range(0, stop, self.batch_size):
            samples = [self.dataset[int(i)] for i in order[start:start + self.batch_size]]

            if self.collate_fn is None:
                yield _collate(samples, self.device)
            else:
                batch = self.collate_fn(samples)
                yield batch if self.device is None else _move_batch(batch, self.device)

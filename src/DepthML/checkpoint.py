import json
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .block import Block
from .optimizers.base_optimizer import BaseOptimizer
from .optimizers.schedulers import _Scheduler

###
###
###

def _checkpoint_optimizer(optimizer: BaseOptimizer | None, scheduler: _Scheduler | None) -> BaseOptimizer | None:
    if scheduler is None:
        return optimizer

    if optimizer is not None and scheduler.optimizer is not optimizer:
        raise ValueError("Scheduler must use the checkpoint optimizer.")

    return scheduler.optimizer

def _optimizer_keys(model: Block, optimizer: BaseOptimizer) -> list[str]:
    keys = {id(tensor): name for name, tensor in model._state_tensors().items()}

    try:
        return [keys[id(tensor)] for tensor in optimizer._tensors()]
    except KeyError as exc:
        raise ValueError("Optimizer parameters must belong to the model.") from exc

###
###
###

def _write_arrays(state, arrays):
    if isinstance(state, dict):
        return {name: _write_arrays(value, arrays) for name, value in state.items()}
    if isinstance(state, (list, tuple)):
        return [_write_arrays(value, arrays) for value in state]
    if isinstance(state, (np.ndarray, np.generic)):
        array = np.asarray(state)

        if array.dtype.hasobject:
            raise TypeError("Checkpoint arrays must use a numeric dtype.")

        key = f"a{len(arrays)}"
        arrays[key] = array
        return {"scalar" if isinstance(state, np.generic) else "array": key}

    return state

def _read_arrays(state, archive):
    if isinstance(state, dict):
        if state.keys() == {"array"} and isinstance(state["array"], str):
            return archive[state["array"]]
        if state.keys() == {"scalar"} and isinstance(state["scalar"], str):
            value = archive[state["scalar"]]

            if value.ndim:
                raise ValueError("Checkpoint scalar must use a zero-dimensional array.")

            return value[()]

        return {name: _read_arrays(value, archive) for name, value in state.items()}
    if isinstance(state, list):
        return [_read_arrays(value, archive) for value in state]

    return state

def _save_archive(path, state) -> None:
    arrays = {}
    metadata = json.dumps(_write_arrays(state, arrays), separators=(",", ":"))

    path = Path(path)
    temp = None

    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            np.savez(file, metadata=metadata, **arrays)

        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

@contextmanager
def _open_archive(path, kind):
    archive = np.load(path, allow_pickle=False)

    if isinstance(archive, np.ndarray):
        raise ValueError(f"{kind} must be a NumPy archive.")

    try:
        with archive:
            metadata = archive["metadata"]

            if metadata.ndim or metadata.dtype.kind != "U":
                raise ValueError(f"Invalid {kind.lower()} metadata.")

            yield json.loads(metadata.item()), archive
    except KeyError as exc:
        raise ValueError(f"{kind} entry is missing.") from exc

###
###
###

def save_checkpoint(
    path: str | PathLike[str],
    model: Block,
    optimizer: BaseOptimizer | None = None,
    *,
    scheduler: _Scheduler | None = None,
) -> None:
    """
    Save weights and running stats to a NumPy archive.

    Parameters
    ----------
    path : str or path-like
        File to write or replace.
    model : Block
        Built model to save.
    optimizer : BaseOptimizer, optional
        Save its settings and buffers to resume training.
    scheduler : scheduler, optional
        Save its progress and its optimizer state.
    """
    optimizer = _checkpoint_optimizer(optimizer, scheduler)
    state = {"version": 2, "model": model.state_dict()}

    if optimizer is not None:
        state["optimizer_keys"] = _optimizer_keys(model, optimizer)
        state["optimizer"] = optimizer.state_dict()

    if scheduler is not None:
        scheduler._check_groups()
        state["scheduler"] = scheduler.state_dict()

    _save_archive(path, state)

def load_checkpoint(
    path: str | PathLike[str],
    model: Block,
    optimizer: BaseOptimizer | None = None,
    *,
    scheduler: _Scheduler | None = None,
) -> None:
    """
    Restore weights and running stats on the current devices.

    Parameters
    ----------
    path : str or path-like
        Checkpoint made by `save_checkpoint`.
    model : Block
        Built model with matching state.
    optimizer : BaseOptimizer, optional
        Optimizer with the saved type and parameter order.
    scheduler : scheduler, optional
        Scheduler with the saved type and settings. Restore its progress and optimizer rates.
    """
    optimizer = _checkpoint_optimizer(optimizer, scheduler)

    with _open_archive(path, "Checkpoint") as (state, archive):
        if not isinstance(state, dict) or state.get("version") not in (1, 2):
            raise ValueError("Unsupported checkpoint version.")

        restore_optimizer = None

        if optimizer is not None:
            if "optimizer" not in state:
                raise ValueError("Checkpoint has no optimizer state.")

            keys = state.get("optimizer_keys")
            expected_keys = _optimizer_keys(model, optimizer)

            if keys != expected_keys and isinstance(keys, list) and all(isinstance(key, str) for key in keys):
                aliases = model._state_aliases(keys)
                keys = [aliases.get(key, key) for key in keys]

            if keys != expected_keys:
                raise ValueError("Optimizer parameter order must match the checkpoint.")

            restore_optimizer = optimizer._prepare_state_dict(_read_arrays(state["optimizer"], archive))

        restore_scheduler = None

        if scheduler is not None:
            if "scheduler" not in state:
                raise ValueError("Checkpoint has no scheduler state.")

            restore_scheduler = scheduler._prepare_state_dict(
                _read_arrays(state["scheduler"], archive), restore_rates=False
            )

        restore_model = model._prepare_state_dict(_read_arrays(state["model"], archive))

    restore_model()

    if restore_optimizer is not None:
        restore_optimizer()
    if restore_scheduler is not None:
        restore_scheduler()

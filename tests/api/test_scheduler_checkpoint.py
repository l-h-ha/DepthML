import numpy as np
import pytest

from depthml import AdamW, Linear, Sequential, StepLR, Tensor, load_checkpoint, save_checkpoint

def _setup(device, step_size=1, rate=0.05, grouped=True):
    linear = Linear(2)
    model = Sequential(linear, device=device)
    model.build((2,))
    parameters = model.parameters()
    if grouped:
        parameters = [
            {"params": [linear.w], "learning_rate": rate},
            {"params": [linear.b], "learning_rate": rate/2, "weight_decay": 0.0},
        ]

    optim = AdamW(parameters, learning_rate=rate)
    return model, StepLR(optim, step_size)

def _step(model, schedule, x):
    schedule.optimizer.zero_grad()
    model(x).sum().backward()
    schedule.optimizer.step()
    schedule.step()

@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_checkpoint_restores_groups_and_scheduler(tmp_path, device):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA is unavailable.")

    model, schedule = _setup(device)
    x = Tensor([[1., 3.], [2., 4.]], device=device)
    _step(model, schedule, x)
    path = tmp_path / "training.npz"
    save_checkpoint(path, model, scheduler=schedule)

    restored, resumed = _setup(device, rate=0.4)
    load_checkpoint(path, restored, scheduler=resumed)

    assert resumed.state_dict() == schedule.state_dict()

    _step(model, schedule, x)
    _step(restored, resumed, x)
    state = restored.state_dict()
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(state[name], value)

def test_checkpoint_checks_scheduler_before_restoring_model(tmp_path):
    model, schedule = _setup("cpu")
    model[0].w.data.fill(3)
    path = tmp_path / "training.npz"
    save_checkpoint(path, model, scheduler=schedule)

    restored, resumed = _setup("cpu", step_size=2)
    state = restored.state_dict()
    with pytest.raises(ValueError, match="Scheduler"):
        load_checkpoint(path, restored, scheduler=resumed)

    for name, value in restored.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

@pytest.mark.parametrize("grouped", (False, True))
def test_checkpoint_keeps_manually_set_learning_rate(tmp_path, grouped):
    model, schedule = _setup("cpu", rate=0.2, grouped=grouped)
    x = Tensor([[1., 3.], [2., 4.]])
    _step(model, schedule, x)
    optim = schedule.optimizer
    rate = np.float32(0.025)
    if grouped:
        groups = optim.param_groups
        groups[0]["learning_rate"] = rate
        optim.parameters = groups
    else:
        optim.learning_rate = rate

    path = tmp_path / "training.npz"
    save_checkpoint(path, model, scheduler=schedule)
    restored, resumed = _setup("cpu", rate=0.3, grouped=grouped)
    load_checkpoint(path, restored, scheduler=resumed)

    assert resumed.state_dict() == schedule.state_dict()
    assert resumed.optimizer._learning_rates() == optim._learning_rates()
    assert isinstance(resumed.optimizer._learning_rates()[0], np.float32)
    _step(model, schedule, x)
    _step(restored, resumed, x)
    state = restored.state_dict()
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(state[name], value)

def test_checkpoint_rejects_changed_scheduler_groups(tmp_path):
    model, schedule = _setup("cpu")
    schedule.optimizer.parameters = list(reversed(schedule.optimizer.param_groups))
    path = tmp_path / "training.npz"
    with pytest.raises(ValueError, match="parameter groups changed"):
        save_checkpoint(path, model, scheduler=schedule)

    assert not path.exists()

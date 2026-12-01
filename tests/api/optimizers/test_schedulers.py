import json

import numpy as np
import pytest
from depthtensor import Tensor

from depthml.optimizers.schedulers import CosineAnnealingLR, StepLR
from depthml.optimizers.sgd import SGD

def test_step_lr_uses_starting_rate_for_first_update():
    w = Tensor([5.0], requires_grad=True)
    w.one_grad()
    optim = SGD([w], learning_rate=1.0)
    schedule = StepLR(optim, 2, gamma=0.5)

    for rate in (1.0, 1.0, 0.5, 0.5, 0.25):
        assert optim.learning_rate == rate
        optim.step()
        schedule.step()

    np.testing.assert_array_equal(w.data, [1.75])

def test_cosine_lr_holds_final_rate():
    optim = SGD([], learning_rate=0.9)
    schedule = CosineAnnealingLR(optim, 4, min_lr=0.1)

    assert optim.learning_rate == 0.9
    schedule.step()

    assert optim.learning_rate == pytest.approx(0.5 + 0.2*np.sqrt(2))
    schedule.step()

    assert optim.learning_rate == pytest.approx(0.5)
    for _ in range(3):
        schedule.step()

    assert optim.learning_rate == 0.1

@pytest.mark.parametrize("kind", [StepLR, CosineAnnealingLR])
def test_scheduler_resumes_with_optimizer_state(kind):
    optim = SGD([], learning_rate=0.4)
    schedule = kind(optim, 4)
    for _ in range(5):
        schedule.step()

    saved = json.loads(json.dumps(schedule.state_dict()))
    restored_optim = SGD([], learning_rate=0.1)
    restored_optim.load_state_dict(optim.state_dict())
    restored = kind(restored_optim, 4)
    restored_optim.learning_rate = 0.9
    restored.load_state_dict(saved)

    assert restored.state_dict() == schedule.state_dict()
    for _ in range(5):
        assert restored_optim.learning_rate == optim.learning_rate
        restored.step()
        schedule.step()

def test_scheduler_rejects_bad_state_before_setting_rate():
    optim = SGD([], learning_rate=0.1)
    schedule = StepLR(optim, 2)
    schedule.step()
    state = schedule.state_dict()

    wrong = StepLR(optim, 3).state_dict()
    with pytest.raises(ValueError, match="settings"):
        schedule.load_state_dict(wrong)

    with pytest.raises(ValueError, match="steps"):
        schedule.load_state_dict(dict(state, steps=-1))

    assert optim.learning_rate == 0.1
    assert schedule.state_dict() == state

@pytest.mark.parametrize("count", [0, -1, 2.5, True])
def test_schedulers_require_positive_steps(count):
    optim = SGD([])
    with pytest.raises(ValueError, match="step_size"):
        StepLR(optim, count)

    with pytest.raises(ValueError, match="total_steps"):
        CosineAnnealingLR(optim, count)

def test_schedulers_check_rates():
    optim = SGD([], learning_rate=0.2)
    with pytest.raises(ValueError, match="min_lr"):
        CosineAnnealingLR(optim, 2, min_lr=0.3)

    with pytest.raises(ValueError, match="gamma"):
        StepLR(optim, 2, gamma=float("inf"))

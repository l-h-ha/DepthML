import numpy as np
import pytest
from depthtensor import Tensor

from depthml.optimizers.adam import Adam
from depthml.optimizers.adamw import AdamW
from depthml.optimizers.rmsprop import RMSprop
from depthml.optimizers.schedulers import CosineAnnealingLR, StepLR
from depthml.optimizers.sgd import SGD

@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("optimizer_type", (SGD, Adam, AdamW, RMSprop))
def test_grouped_updates_match_separate_optimizers(device, optimizer_type):
    xp = np if device == "cpu" else pytest.importorskip("cupy")
    if device == "cuda" and not xp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    a, b, c, d = (Tensor([1., -2.], device=device, requires_grad=True) for _ in range(4))
    optim = optimizer_type([
        {"params": [("a", a), a], "learning_rate": 0.1},
        {"params": iter([b]), "learning_rate": 0.01, "weight_decay": 0.25},
    ], weight_decay=0.0)
    first = optimizer_type([c], learning_rate=0.1, weight_decay=0.0)
    second = optimizer_type([d], learning_rate=0.01, weight_decay=0.25)

    for g in ([0.2, -0.3], [-0.1, 0.4]):
        for p in (a, b, c, d):
            p.grad = xp.asarray(g)

        optim.step()
        first.step()
        second.step()

    xp.testing.assert_allclose(a.data, c.data)
    xp.testing.assert_allclose(b.data, d.data)
    assert [group["learning_rate"] for group in optim.param_groups] == [0.1, 0.01]

def test_adamw_keeps_decay_out_of_moments():
    p = Tensor([2., -5.], requires_grad=True)
    missing = Tensor([3.], requires_grad=True)
    p.zero_grad()
    optim = AdamW([p, missing], learning_rate=0.1, weight_decay=0.3)

    optim.step()

    np.testing.assert_allclose(p.data, [1.94, -4.85])
    np.testing.assert_array_equal(optim.m[id(p)], 0.)
    np.testing.assert_array_equal(optim.v[id(p)], 0.)
    assert missing.item() == 3. and id(missing) not in optim.m

def test_group_options_reject_bad_input():
    p = Tensor([1.], requires_grad=True)
    with pytest.raises(ValueError, match="one group"):
        AdamW([{"params": [p]}, {"params": [("p", p)]}])

    with pytest.raises(ValueError, match="option"):
        AdamW([{"params": [p], "momentum": 0.9}])

    with pytest.raises(ValueError, match="params"):
        AdamW([{"learning_rate": 0.01}])

@pytest.mark.parametrize("schedule_type", (StepLR, CosineAnnealingLR))
def test_group_rates_resume_from_state(schedule_type):
    a, b, c, d = (Tensor([1.], requires_grad=True) for _ in range(4))
    optim = AdamW([
        {"params": [a], "learning_rate": 0.1, "weight_decay": 0.25},
        {"params": [b], "learning_rate": 0.01},
    ])
    resumed = AdamW([{"params": [c]}, {"params": [d]}])
    schedule = schedule_type(optim, 2)
    restored = schedule_type(resumed, 2)

    for _ in range(2):
        schedule.step()

    resumed.load_state_dict(optim.state_dict())
    restored.load_state_dict(schedule.state_dict())

    assert restored.state_dict() == schedule.state_dict()
    assert resumed.param_groups[0]["weight_decay"] == 0.25
    assert resumed.param_groups[1]["weight_decay"] == 0.01

    for _ in range(3):
        assert resumed._learning_rates() == optim._learning_rates()
        schedule.step()
        restored.step()

def test_group_state_rejects_different_boundaries():
    params = [Tensor([1.], requires_grad=True) for _ in range(3)]
    source = SGD([{"params": params[:1]}, {"params": params[1:]}])
    target = SGD([{"params": params[:2]}, {"params": params[2:]}], learning_rate=0.2)
    before = target.state_dict()

    with pytest.raises(ValueError, match="sizes"):
        target.load_state_dict(source.state_dict())

    assert target.state_dict() == before

def test_scheduler_checks_group_count_before_changing_rates():
    a, b = (Tensor([1.], requires_grad=True) for _ in range(2))
    optim = SGD([a, b], learning_rate=0.4)
    schedule = StepLR(optim, 1, gamma=0.5)
    optim.parameters = [{"params": [a], "learning_rate": 0.1}, {"params": [b], "learning_rate": 0.2}]
    before = schedule.state_dict()

    with pytest.raises(ValueError, match="group counts"):
        schedule.step()

    assert optim._learning_rates() == (0.1, 0.2)
    assert schedule.state_dict() == before

@pytest.mark.parametrize("reorder", (False, True))
def test_scheduler_rejects_changed_groups_before_changing_rates(reorder):
    a, b, c = (Tensor([1.], requires_grad=True) for _ in range(3))
    optim = SGD([{"params": [a], "learning_rate": 0.2}, {"params": [b], "learning_rate": 0.02}])
    schedule = StepLR(optim, 1, gamma=0.5)
    before = schedule.state_dict()
    groups = optim.param_groups
    if reorder:
        groups.reverse()
    else:
        groups[1]["params"] = [c]

    optim.parameters = groups
    rates = optim._learning_rates()
    with pytest.raises(ValueError, match="parameter groups changed"):
        schedule.step()

    with pytest.raises(ValueError, match="parameter groups changed"):
        schedule.load_state_dict(before)

    assert optim._learning_rates() == rates
    assert schedule.state_dict() == before

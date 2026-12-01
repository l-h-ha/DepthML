import numpy as np
import pytest
from depthtensor import Tensor

from depthml import Adam, AdamW

@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_adamw_decays_weights_with_float16_options(device):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA is unavailable.")

    weight = Tensor([10000.], dtype="float32", device=device, requires_grad=True)
    rate = np.float16(0.01)
    opt = AdamW([{"params": [weight], "learning_rate": rate, "weight_decay": rate}])
    weight.zero_grad()
    opt.step()

    expected = np.float32(1.0 - float(rate)**2) * np.float32(10000.)

    assert weight.item() == expected

@pytest.mark.parametrize("kind", (Adam, AdamW))
@pytest.mark.parametrize("name", ("beta_1", "beta_2"))
def test_adam_rejects_betas_at_one(kind, name):
    weight = Tensor([1.], requires_grad=True)
    with pytest.raises(ValueError, match=name):
        kind([weight], **{name: 1.0})

    with pytest.raises(ValueError, match=name):
        kind([{"params": [weight], name: 1.0}])

def test_adamw_checks_betas_in_saved_groups_before_restoring():
    weight = Tensor([1.], requires_grad=True)
    opt = AdamW([{"params": [weight]}])
    state = opt.state_dict()
    state["settings"]["t"] = 2
    state["groups"][0]["settings"]["beta_1"] = 1.0

    with pytest.raises(ValueError, match="beta_1"):
        opt.load_state_dict(state)

    assert opt.t == 0
    assert opt.param_groups[0]["beta_1"] == 0.9

def test_adamw_checks_a_changed_beta_before_updating_weights():
    weight = Tensor([1.], requires_grad=True)
    weight.one_grad()
    opt = AdamW([weight])
    opt.beta_2 = 1.0

    with pytest.raises(ValueError, match="beta_2"):
        opt.step()

    assert opt.t == 0 and not opt.m and not opt.v
    assert weight.item() == 1.

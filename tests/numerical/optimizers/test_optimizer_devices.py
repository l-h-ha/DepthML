import numpy as np
import pytest
from depthtensor import Tensor

from depthml.optimizers import Adam, RMSprop, SGD
from depthml.utils import clip_grad_norm, get_xp

@pytest.fixture
def cp():
    cupy = pytest.importorskip("cupy")
    if not cupy.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    return cupy

@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        request.getfixturevalue("cp")

    return request.param

@pytest.mark.parametrize("optimizer", [Adam, RMSprop, SGD])
def test_optimizer_updates_cpu_and_cuda_tensors(optimizer, cp):
    p = Tensor(1.0, dtype=np.float32, requires_grad=True)
    q = Tensor(1.0, dtype=np.float32, device="cuda", requires_grad=True)
    params = [("p", p), q]
    optim = optimizer(iter(params), learning_rate=0.1)

    p.grad = np.array(0.25, dtype=np.float32)
    q.grad = cp.asarray(p.grad)
    optim.step()

    assert optim.parameters[0][1] is p
    assert optim.parameters[1] is q
    assert p.item() != 1.0
    assert q.item() == pytest.approx(p.item())

    optim.zero_grad()

    assert p.grad.item() == 0.0
    assert q.grad.item() == 0.0

@pytest.mark.parametrize("optimizer", [Adam, RMSprop, SGD])
@pytest.mark.parametrize("change", ["shape", "dtype", "device"])
def test_optimizer_resets_changed_state(optimizer, change, device, request):
    if change == "device":
        request.getfixturevalue("cp")

    options = {"learning_rate": 0.1}
    if optimizer is SGD:
        options["momentum"] = 0.9

    p = Tensor([1.0, 1.0], dtype=np.float32, device=device, requires_grad=True)
    optim = optimizer([p], **options)
    p.sum().backward()
    optim.step()

    factor = 2.0
    if change == "shape":
        p.data = get_xp(p.data).ones(3, dtype=p.dtype)
    elif change == "dtype":
        p.data = p.data.astype(np.float64)
        factor = 1e40
    else:
        p.requires_grad = False
        p.to_device("cpu" if device == "cuda" else "cuda", in_place=True)
        p.requires_grad = True

    q = Tensor(p.data.copy(), device=p.device, requires_grad=True)
    fresh = optimizer([q], **options)
    for param, updater in ((p, optim), (q, fresh)):
        (param * factor).sum().backward()
        updater.step()

    get_xp(p.data).testing.assert_allclose(p.data, q.data)

@pytest.mark.parametrize("optimizer", [Adam, RMSprop, SGD])
def test_optimizer_updates_repeated_tensor_once(optimizer, device):
    p = Tensor(1.0, device=device, requires_grad=True)
    q = Tensor(1.0, device=device, requires_grad=True)
    (p + q).backward()

    optimizer([("shared", p), p], learning_rate=0.1).step()
    optimizer([q], learning_rate=0.1).step()

    assert p.item() == q.item()

@pytest.mark.parametrize("optimizer", [Adam, RMSprop, SGD])
def test_optimizer_skips_frozen_params(optimizer, device):
    p = Tensor(2.0, device=device, requires_grad=True)
    q = Tensor(3.0, device=device, requires_grad=True)
    optim = optimizer([("p", p), q], learning_rate=0.1)
    (p*p + q*q).backward()
    optim.step()

    p_value, q_value = p.item(), q.item()
    p.requires_grad = False
    optim.step()

    assert p.item() == p_value
    assert q.item() < q_value

    optim.zero_grad()

    assert p.grad is None
    assert q.grad.item() == 0.0

def test_sgd_float16_momentum(device):
    p = Tensor(0.0, dtype=np.float16, device=device, requires_grad=True)
    factor = Tensor(40000.0, dtype=np.float16, device=device)
    optim = SGD([p], learning_rate=0.001, momentum=0.9)

    for _ in range(2):
        optim.zero_grad()
        ((p - p.item()) * factor).backward()
        optim.step()

    assert p.dtype == np.float16
    assert p.item() == -116.0
    assert optim.velocities[id(p)].item() == 76000.0

def test_sgd_float16_small_learning_rate(device):
    p = Tensor(0.0, dtype=np.float16, device=device, requires_grad=True)
    factor = Tensor(40000.0, dtype=np.float16, device=device)
    (p * factor).backward()

    SGD([p], learning_rate=1e-9).step()

    assert p.dtype == np.float16
    assert p.item() == np.float16(-4e-5)

@pytest.mark.parametrize("optimizer, expected", [(Adam, 0.9), (RMSprop, 1 - 0.1 / np.sqrt(0.1))])
def test_optimizer_squares_float16_gradients_in_float32(optimizer, expected):
    p = Tensor(1.0, dtype=np.float16, requires_grad=True)
    p.grad = np.array(600.0, dtype=np.float16)
    optim = optimizer([p], learning_rate=0.1)

    optim.step()

    assert p.dtype == np.float16
    assert p.item() == pytest.approx(expected, abs=5e-4)

@pytest.mark.parametrize("optimizer, expected", [(Adam, 0.9), (RMSprop, 1 - 0.1 / np.sqrt(0.1))])
def test_optimizer_scales_large_gradients_before_squaring(optimizer, expected, device):
    p = Tensor(1.0, dtype=np.float32, device=device, requires_grad=True)
    factor = Tensor(5e19, dtype=np.float32, device=device)
    (p * factor).backward()
    optim = optimizer([p], learning_rate=0.1)

    optim.step()

    assert np.isfinite(optim.v[id(p)].item())
    assert p.item() == pytest.approx(expected)

def test_numpy_scalar_uses_numpy():
    assert get_xp(np.float32(0.5)) is np

def test_clip_grad_norm_float16():
    p = Tensor(np.zeros(2, dtype=np.float16), requires_grad=True)
    p.grad = np.array([300.0, 400.0], dtype=np.float16)

    norm = clip_grad_norm([p], 5.0)

    assert norm == 500.0
    assert p.grad.dtype == np.float16
    np.testing.assert_array_equal(p.grad, [3.0, 4.0])

def test_clip_grad_norm_mixed_devices(cp):
    p = Tensor(0.0, dtype=np.float32, requires_grad=True)
    q = Tensor(0.0, dtype=np.float16, device="cuda", requires_grad=True)

    p.grad = np.array(300.0, dtype=np.float32)
    q.grad = cp.array(400.0, dtype=cp.float16)
    norm = clip_grad_norm([("p", p), q], 5.0)

    assert norm == 500.0
    assert p.grad.item() == pytest.approx(3.0)
    assert q.grad.item() == 4.0

def test_clip_grad_norm_counts_repeated_tensor_once(device):
    p = Tensor(1.0, device=device, requires_grad=True)
    (4.0 * p).backward()

    norm = clip_grad_norm([p, ("shared", p)], 2.0)

    assert norm == 4.0
    assert p.grad.item() == 2.0

def test_clip_grad_norm_skips_frozen_params(device):
    p = Tensor(1.0, device=device, requires_grad=True)
    q = Tensor(1.0, device=device, requires_grad=True)
    (p * 40 + q * 3).backward()
    p.requires_grad = False

    norm = clip_grad_norm([("p", p), q], 4.0)

    assert norm == 3.0
    assert p.grad.item() == 40.0
    assert q.grad.item() == 3.0

@pytest.mark.parametrize("magnitude", [1e-9, 1e-200])
def test_clip_grad_norm_small_norms(magnitude, device):
    p = Tensor(1.0, dtype=np.float64, device=device, requires_grad=True)
    (p * magnitude).backward()

    norm = clip_grad_norm([p], 2 * magnitude)

    assert norm == pytest.approx(magnitude, abs=0.0)
    assert p.grad.item() == magnitude

    norm = clip_grad_norm([p], magnitude / 2)

    assert norm == pytest.approx(magnitude, abs=0.0)
    assert p.grad.item() == pytest.approx(magnitude / 2, abs=0.0)

@pytest.mark.parametrize("magnitude, expected", [(1e200, 1e200 * np.sqrt(2)), (1.7e308, float("inf"))])
def test_clip_grad_norm_large_float64(magnitude, expected):
    p = Tensor(np.zeros(2, dtype=np.float64), requires_grad=True)
    p.grad = np.array([magnitude, -magnitude], dtype=np.float64)

    norm = clip_grad_norm([p], 1.0)

    assert norm == pytest.approx(expected)
    np.testing.assert_allclose(p.grad, np.array([1, -1]) / np.sqrt(2))

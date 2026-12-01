import numpy as np

from depthtensor import Tensor

from depthml.layers.linear import Linear

def test_forward_math():
    """Verify X @ W + b match numpy calculation."""
    batch, in_dim, out_dim = 2, 3, 4

    x_np = np.random.randn(batch, in_dim).astype(np.float32)
    w_np = np.random.randn(in_dim, out_dim).astype(np.float32)
    b_np = np.random.randn(out_dim).astype(np.float32)

    layer = Linear(units=out_dim)
    layer.build((batch, in_dim), device="cpu")

    layer.w.data = w_np.copy()
    layer.b.data = b_np.copy()

    x = Tensor(x_np)
    y = layer(x)

    expected_y = x_np @ w_np + b_np

    np.testing.assert_allclose(y.data, expected_y, rtol=1e-5)

def test_backward_gradient_w():
    """Verify gradients for Weights (dW)."""
    # X shape: (1, 2)
    # W shape: (2, 1)
    # Y shape: (1, 1)
    # Y = X @ W (ignore bias for simplicity)

    x_np = np.array([[1.0, 2.0]], dtype=np.float32)
    w_np = np.array([[0.5], [0.5]], dtype=np.float32)

    x = Tensor(x_np, requires_grad=False)

    layer = Linear(units=1)
    layer.build(x.shape, device="cpu")
    layer.w.data = w_np
    layer.b.data = np.zeros((1,), dtype=np.float32)

    # Forward
    y = layer(x)  # [[1*0.5 + 2*0.5]] = [[1.5]]

    assert layer.w.shape == (2, 1)
    assert layer.b.shape == (1,)
    assert x.shape == (1, 2)
    assert y.shape == (1, 1)
    assert y.item() == 1.5

    # Set gradient from upstream (dy = 1.0)
    y.backward(np.array([[1.0]], dtype=np.float32))

    # Expected dW:
    # dL/dW = X.T @ dL/dY
    # [[1], [2]] @ [[1]] = [[1], [2]]
    expected_dw = np.array([[1.0], [2.0]], dtype=np.float32)

    np.testing.assert_allclose(layer.w.grad, expected_dw)

def test_backward_gradient_x():
    """Verify gradients for Input (dX)."""
    # X shape: (1, 2)
    # W shape: (2, 1)

    x_np = np.array([[1.0, 2.0]], dtype=np.float32)
    w_np = np.array([[3.0], [4.0]], dtype=np.float32)

    x = Tensor(x_np, requires_grad=True)

    layer = Linear(units=1)
    layer.build(x.shape, device="cpu")
    layer.w.data = w_np
    layer.b.data = np.zeros((1,), dtype=np.float32)

    y = layer(x)

    # Upstream grad = 1
    y.backward(np.array([[1.0]], dtype=np.float32))

    # Expected dX:
    # dL/dX = dL/dY @ W.T
    # [[1]] @ [[3, 4]] = [[3, 4]]
    expected_dx = np.array([[3.0, 4.0]], dtype=np.float32)

    np.testing.assert_allclose(x.grad, expected_dx)

def test_backward_gradient_bias():
    """Verify gradients for Bias (db)."""
    # Batch size 2
    # Y_grad = [[1, 2], [3, 4]] (Batch=2, Units=2)

    x_np = np.random.randn(2, 2)
    x = Tensor(x_np)

    layer = Linear(units=2)
    layer.build(x.shape, device="cpu")

    y = layer(x)

    # Mock upstream gradient
    grad_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    y.backward(grad_np)

    # Expected db:
    # Sum of gradients across batch axis (axis 0)
    # [1+3, 2+4] = [4, 6]
    expected_db = np.array([4.0, 6.0], dtype=np.float32)

    np.testing.assert_allclose(layer.b.grad, expected_db)

def test_broadcasting_shapes_3d():
    """Verify gradients work correctly when input is 3D (Sequence data)."""
    # X: (1, 2, 2) -> Batch 1, Seq 2, Feat 2
    x_np = np.ones((1, 2, 2), dtype=np.float32)
    # W: (2, 1)
    w_np = np.ones((2, 1), dtype=np.float32)

    x = Tensor(x_np, requires_grad=True)
    layer = Linear(units=1)
    layer.build(x.shape, device="cpu")
    layer.w.data = w_np
    layer.b.data = np.zeros((1,), dtype=np.float32)

    y = layer(x)  # Output shape should be (1, 2, 1)

    assert y.shape == (1, 2, 1)

    # dL/dy = all ones
    y.backward(np.ones((1, 2, 1), dtype=np.float32))

    # Check Bias Grad
    # The bias adds to every element in the output.
    # Output has 1*2*1 = 2 elements.
    # Grad sum = 2.0
    expected_db = np.array([2.0], dtype=np.float32)

    np.testing.assert_allclose(layer.b.grad, expected_db)

def test_vector_input_backward():
    x = Tensor(np.array([2.0, 3.0], dtype=np.float32), requires_grad=True)
    layer = Linear(units=2)
    layer.build(x.shape, device="cpu")
    layer.w.data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    y = layer(x)
    seed = np.array([1.0, 2.0], dtype=np.float32)
    y.backward(seed)

    np.testing.assert_array_equal(y.data, [11.0, 16.0])
    np.testing.assert_array_equal(x.grad, [5.0, 11.0])
    np.testing.assert_array_equal(layer.w.grad, np.outer(x.data, seed))
    np.testing.assert_array_equal(layer.b.grad, seed)

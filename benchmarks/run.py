import json
import os
import subprocess
import sys
from itertools import permutations
from statistics import median
from time import perf_counter_ns

import numpy as np

FRAMEWORKS = ("DepthML", "PyTorch", "TensorFlow")
LR = 0.01
WARMUP = 25
STEPS = 150

def inputs():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((64, 128), dtype=np.float32)
    y = rng.standard_normal((64, 10), dtype=np.float32)
    w1 = rng.standard_normal((128, 64), dtype=np.float32) * 0.05
    w2 = rng.standard_normal((64, 10), dtype=np.float32) * 0.05
    return x, y, [w1, np.zeros(64, np.float32), w2, np.zeros(10, np.float32)]

def reference(x, y, weights):
    w1, b1, w2, b2 = weights
    z = x @ w1 + b1
    h = np.maximum(z, 0)
    error = h @ w2 + b2 - y

    g2 = error * (2 / error.size)
    g1 = (g2 @ w2.T) * (z > 0)
    grads = [x.T @ g1, g1.sum(axis=0), h.T @ g2, g2.sum(axis=0)]
    return (error**2).mean(), [p - LR * g for p, g in zip(weights, grads)]

###

def depthml_step(x, y, weights):
    import depthml as dml

    model = dml.Sequential(dml.Linear(64), dml.ReLU(), dml.Linear(10))
    model.build((128,))
    params = [p for _, p in model.parameters()]

    for param, data in zip(params, weights):
        param.data = data.copy()

    x, y = dml.Tensor(x), dml.Tensor(y)
    loss_fn = dml.MeanSquaredError()
    optim = dml.SGD(params, learning_rate=LR)

    def step():
        optim.zero_grad()
        loss = loss_fn(y, model(x))
        loss.backward()
        optim.step()
        return loss

    return step, lambda: [p.data for p in params]

def pytorch_step(x, y, weights):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    model = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))

    with torch.no_grad():
        for param, data in zip(model.parameters(), weights):
            param.copy_(torch.from_numpy(data.T))

    x, y = torch.from_numpy(x), torch.from_numpy(y)
    loss_fn = torch.nn.MSELoss()
    optim = torch.optim.SGD(model.parameters(), lr=LR)

    def step():
        optim.zero_grad(set_to_none=False)
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.step()
        return loss

    return step, lambda: [p.detach().numpy().T for p in model.parameters()]

def tensorflow_step(x, y, weights):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.set_visible_devices([], "GPU")

    model = tf.keras.Sequential([
        tf.keras.Input((128,)),
        tf.keras.layers.Dense(64),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dense(10),
    ])
    model.set_weights(weights)

    x, y = tf.constant(x), tf.constant(y)
    loss_fn = tf.keras.losses.MeanSquaredError()
    optim = tf.keras.optimizers.SGD(learning_rate=LR)

    def step():
        with tf.GradientTape() as tape:
            loss = loss_fn(y, model(x))

        grads = tape.gradient(loss, model.trainable_variables)
        optim.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    return step, model.get_weights

###

def measure(make_step):
    x, y, weights = inputs()
    expected_loss, expected_weights = reference(x, y, weights)
    step, get_weights = make_step(x, y, weights)
    loss = step()
    actual_loss = loss.item() if hasattr(loss, "item") else loss.numpy()
    np.testing.assert_allclose(actual_loss, expected_loss, rtol=1e-5)

    updated = get_weights()
    assert len(updated) == len(expected_weights)

    for actual, expected in zip(updated, expected_weights):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)

    for _ in range(WARMUP):
        step()

    timings = []

    for _ in range(STEPS):
        start = perf_counter_ns()
        step()
        timings.append((perf_counter_ns() - start) / 1000)

    return median(timings)

def run():
    env = os.environ | dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1")
    results = {name: [] for name in FRAMEWORKS}

    for order in permutations(FRAMEWORKS):
        result = subprocess.check_output([sys.executable, __file__, *order], env=env, text=True)
        timings = json.loads(result)
        for name, value in timings.items():
            results[name].append(value)

    for name, values in results.items():
        print(f"{name:10} {median(values):8.2f} ({min(values):.2f}–{max(values):.2f}) µs")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        steps = dict(zip(FRAMEWORKS, (depthml_step, pytorch_step, tensorflow_step)))
        print(json.dumps({name: measure(steps[name]) for name in sys.argv[1:]}))

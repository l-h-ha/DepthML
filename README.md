# DepthML

Neural network layers, losses, and optimizers for [DepthTensor](https://github.com/l-h-ha/DepthTensor).

## Install

```sh
python -m pip install "depthml==0.3.0"
```

DepthML 0.3.0 requires DepthTensor 3.0.1 or later in the 3.x series. To install both from sibling checkouts, run this from the DepthML root.

```sh
python -m pip install ../DepthTensor .
```

Use `device="cuda"` for the model and tensors after [setting up DepthTensor for CUDA](https://github.com/l-h-ha/DepthTensor#cpu--cuda).

## Training

```python
from depthml import Linear, MeanSquaredError, ReLU, SGD, Sequential, Tensor, batches

device = "cpu"
model = Sequential(Linear(8), ReLU(), Linear(1), device=device)
model.build((2,))

x = Tensor([[0., 1.], [1., 0.]], device=device)
y = Tensor([[1.], [0.]], device=device)
loss_fn = MeanSquaredError()
optim = SGD(model.parameters(), learning_rate=0.1)

for _ in range(20):
    optim.zero_grad()
    loss = loss_fn(y, model(x))
    loss.backward()
    optim.step()

print(model.evaluate(batches(x, y, batch_size=2), loss_fn))
```

Pass the input shape without the batch dimension to `build`. Use `shuffle=True` with `batches` for training. `evaluate` uses evaluation mode for its forward passes.
Pass `reduction=Reduction.SUM` to `evaluate` if your custom loss returns a sum.

## Examples

Run these from the repository root.

| Example | Command |
| --- | --- |
| MNIST MLP on CPU | `python -m example.mlp_mnist` |
| MNIST CNN on CUDA | `python -m example.mnist_conv2d` |
| Tiny Transformer that generates text | `python -m example.transformer_text` |
| GRU that forecasts the next time step | `python -m example.gru_forecast` |

The Transformer and GRU examples run on CPU with built-in data.

## Sequence layers

```python
from depthml import Embedding, GRU, Linear, Sequential, Tensor, TransformerEncoderLayer, no_grad

device = "cpu"
model = Sequential(
    Embedding(100, 16),
    TransformerEncoderLayer(16, 4, dim_feedforward=32),
    GRU(16, return_sequences=False),
    Linear(2),
)
model.build((3,))
model.to(device)
model.eval()

tokens = Tensor([[4, 8, 15], [16, 23, 42]], device=device)
with no_grad():
    scores = model(tokens)
```

Attention uses self-attention when given one tensor. `RNN`, `GRU`, and `LSTM` take `(batch, steps, features)` and return all steps by default. Call a recurrent layer with `return_state=True` to get its final state too.

Set `device = "cuda"` to run on CUDA. `model.to()` moves model parameters and buffers. `no_grad()` pauses gradient recording. Both use the current DepthTensor checkout.

`train()` and `eval()` set the mode of nested layers. `named_modules()` and `named_buffers()` list them by path.

## Data and training tools

```python
from depthml import (
    CrossEntropyLoss, DataLoader, Linear, SGD, Sequential, StepLR,
    TensorDataset, accuracy,
)

data = TensorDataset([[0., 1.], [1., 0.]], [0, 1])
loader = DataLoader(data, batch_size=2, shuffle=True)
model = Sequential(Linear(2))
model.build((2,))
optim = SGD(model.parameters(), learning_rate=0.1)
schedule = StepLR(optim, step_size=10)
loss_fn = CrossEntropyLoss()

for x, labels in loader:
    optim.zero_grad()
    logits = model(x)
    loss_fn(labels, logits).backward()
    optim.step()
    schedule.step()
    print(accuracy(labels, logits))
```

Use `CosineAnnealingLR(optim, total_steps=100)` for cosine decay. For regression, use `mae` or `mse`.

```python
from depthml import DataLoader, pad_sequence

loader = DataLoader([[1, 2, 3], [4]], batch_size=2, collate_fn=pad_sequence)
tokens, padding_mask = next(iter(loader))
```

Pass `padding_mask` as `key_padding_mask` to attention or a Transformer encoder layer. For token labels, pad with `padding_value=-100` and set `ignore_index=-100` in the loss and accuracy.

## Save and load a model

Save a built `Sequential` model with built-in layers and activations.

```python
from depthml import Linear, Sequential, load_model, save_model

model = Sequential(Linear(1))
model.build((2,))
save_model("model.npz", model)

restored = load_model("model.npz").eval()
```

`load_model()` builds the model from the file and restores its weights and buffers. It loads on CPU by default. Pass `device="cuda"` to load on CUDA.

## Checkpoints

```python
from depthml import AdamW, Linear, Sequential, StepLR, load_checkpoint, save_checkpoint

backbone, head = Linear(8), Linear(2)
model = Sequential(backbone, head)
model.build((4,))
optim = AdamW([
    {"params": backbone.parameters(), "learning_rate": 1e-4},
    {"params": head.parameters(), "weight_decay": 0.0},
], learning_rate=1e-3)
schedule = StepLR(optim, step_size=10)

save_checkpoint("checkpoint.npz", model, scheduler=schedule)
load_checkpoint("checkpoint.npz", model, scheduler=schedule)
```

Build the model before loading. Pass an optimizer to save its settings and buffers. `scheduler=` saves the scheduler and its optimizer. To resume training, use the same model, optimizer, and parameter groups.
Use `register_parameter(name, tensor)` for weights added after `build()`. Use `register_buffer(name, tensor)` for custom buffers.

## ONNX export

```sh
python -m pip install onnx onnxruntime
```

Use the trained model from the [training example](#training).

```python
import numpy as np
import onnxruntime as ort
from depthml import Tensor, export_onnx, no_grad

model.eval()
export_onnx("model.onnx", model)

x = np.array([[0., 1.], [1., 0.]], dtype=np.float32)
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
actual, = session.run(None, {session.get_inputs()[0].name: x})
with no_grad():
    expected = model(Tensor(x)).data

np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
```

Export supports float32 `Sequential` models with `Linear`, `Conv2d`, `Flatten`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dropout`, `ReLU`, `LeakyReLU`, `ELU`, `Sigmoid`, `Tanh`, and `Softmax`. Batch size can vary, and the sample shape comes from `build()`.

## CPU benchmark

Training step on 64 samples with a 128 → 64 → 10 MLP, ReLU, MSE, and SGD. Median and range across six runs, in ms.

| DepthML | PyTorch | TensorFlow |
| ---: | ---: | ---: |
| 3.02 (1.37–3.94) | **0.64 (0.43–0.90)** | 13.42 (8.22–16.68) |

Intel Core i5-11400H, Windows 11, Python 3.11.15. DepthML 0.3.0, DepthTensor 3.0.0, PyTorch 2.12.1+cpu, TensorFlow 2.21.0.

```sh
python -m pip install torch tensorflow-cpu
python benchmarks/run.py
```

## Build

```sh
python -m pip install build pytest
python -m build
python -m pip install dist/depthml-0.3.0-py3-none-any.whl
python -m pytest -q
```

With PyTorch installed, run `python -m pytest -q tests/numerical/test_pytorch_comparison.py` to compare Transformer outputs, gradients, and an AdamW update.

## License

[MIT](LICENSE)

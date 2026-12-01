from .utils import load_mnist

import depthml as dml
import numpy as np
import time

(X_train, y_train), _ = load_mnist()
y_train = np.eye(10, dtype=np.float32)[y_train]

model = dml.Sequential(
    dml.Conv2d(filters=32, kernel_size=3, stride=1, padding=1),
    dml.LeakyReLU(),
    dml.Conv2d(filters=64, kernel_size=3, stride=2, padding=1),
    dml.LeakyReLU(),
    dml.Flatten(),
    dml.Linear(units=128),
    dml.LeakyReLU(),
    dml.Linear(units=10),
    device="cuda",
)
model.build((1, 28, 28))

optim = dml.SGD(parameters=model.parameters(), learning_rate=0.01, momentum=0.9)
criterion = dml.SoftmaxCategoricalCrossentropy()

BATCH_SIZE = 32
EPOCHS = 5

for epoch in range(EPOCHS):
    start_time = time.time()

    total_acc = 0
    total_loss = 0

    xp = dml.get_xp(model.layers[0].w.data)

    for X_batch, y_batch in dml.batches(
        X_train, y_train, batch_size=BATCH_SIZE, shuffle=True, device=model.device
    ):
        optim.zero_grad()

        y_pred = model(X_batch)
        loss = criterion(y_batch, y_pred)

        loss.backward()
        dml.clip_grad_norm(optim.parameters, max_norm=1.0)
        optim.step()

        total_loss += loss.data * X_batch.shape[0]

        predictions = xp.argmax(y_pred.data, axis=1)
        targets = xp.argmax(y_batch.data, axis=1)
        total_acc += xp.sum(predictions == targets)

        del y_pred

    avg_epoch_acc = total_acc.item() / len(X_train)
    avg_epoch_loss = total_loss.item() / len(X_train)

    optim.learning_rate *= 0.2

    print(
        f"[Epoch {epoch + 1}/{EPOCHS}] "
        f"Loss: {avg_epoch_loss:.4f} "
        f"Accuracy: {avg_epoch_acc:.4f} "
        f"Time: {time.time() - start_time:.2f}s"
    )

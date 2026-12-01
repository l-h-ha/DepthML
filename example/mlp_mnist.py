from .utils import load_mnist

import depthml as dml
import numpy as np
import time

(X_train, y_train), _ = load_mnist()
X_train = X_train.reshape(len(X_train), -1)
y_train = np.eye(10, dtype=np.float32)[y_train]

model = dml.Sequential(
    dml.Linear(units=784),
    dml.LeakyReLU(),
    dml.Linear(units=32),
    dml.LeakyReLU(),
    dml.Linear(units=10),
    device="cpu",
)
model.build((784,))

optim = dml.SGD(parameters=model.parameters(), learning_rate=0.1)
criterion = dml.SoftmaxCategoricalCrossentropy()

BATCH_SIZE = 64
EPOCHS = 5

for epoch in range(EPOCHS):
    start_time = time.time()

    avg_epoch_loss = 0
    avg_epoch_acc = 0

    for X_batch, y_batch in dml.batches(
        X_train, y_train, batch_size=BATCH_SIZE, shuffle=True, device=model.device
    ):
        optim.zero_grad()
        y_pred = model(X_batch)

        loss = criterion(y_batch, y_pred)
        loss.backward()
        optim.step()

        avg_epoch_loss += loss.item() * X_batch.shape[0]
        predictions = np.argmax(y_pred.data, axis=1)
        targets = np.argmax(y_batch.data, axis=1)
        avg_epoch_acc += np.sum(predictions == targets)

    avg_epoch_loss /= len(X_train)
    avg_epoch_acc /= len(X_train)
    print(
        f"[Epoch {epoch + 1}/{EPOCHS}] Loss: {avg_epoch_loss} Accuracy: {avg_epoch_acc} Time: {time.time() - start_time}"
    )

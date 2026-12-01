import depthml as dml
import numpy as np

def main():
    np.random.seed(42)
    steps = 8
    t = np.arange(160, dtype=np.float32)
    series = np.sin(t*0.2) + 0.3*np.cos(t*0.08)
    windows = np.lib.stride_tricks.sliding_window_view(series, steps + 1)
    X = windows[:, :-1, None]
    y = windows[:, -1:]

    ###

    split = 120 - steps
    X_train, y_train = dml.Tensor(X[:split].copy()), dml.Tensor(y[:split].copy())
    X_test, y_test = dml.Tensor(X[split:].copy()), dml.Tensor(y[split:].copy())

    ###

    model = dml.Sequential(dml.GRU(8, return_sequences=False), dml.Linear(1))
    model.build((steps, 1))
    optim = dml.Adam(model.parameters(), learning_rate=0.03)
    criterion = dml.MeanSquaredError()

    ###

    with dml.no_grad():
        before = dml.mae(y_test, model(X_test))

    for _ in range(45):
        optim.zero_grad()
        loss = criterion(y_train, model(X_train))
        loss.backward()
        optim.step()

    ###

    model.eval()
    with dml.no_grad():
        forecast = model(X_test)

    print(f"Test MAE: {before:.4f} -> {dml.mae(y_test, forecast):.4f}")
    print("Forecast (Actual vs. Pred):")
    for actual, predicted in zip(y_test.data[:5, 0], forecast.data[:5, 0]):
        print(f"{actual:7.3f} {predicted:8.3f}")

if __name__ == "__main__":
    main()

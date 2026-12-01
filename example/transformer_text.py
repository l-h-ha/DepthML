import depthml as dml
import numpy as np

TEXT = (
    "the moon is out.\n"
    "the pond is still.\n"
    "a frog jumps in.\n"
    "the ripples spread.\n"
)
CONTEXT = 16
WIDTH = 16
STEPS = 100

def main():
    np.random.seed(7)
    chars = sorted(set(TEXT))
    ids = {ch: i for i, ch in enumerate(chars)}
    tokens = np.array([ids[ch] for ch in TEXT])
    windows = np.lib.stride_tricks.sliding_window_view(tokens, CONTEXT + 1)
    x = dml.Tensor(windows[:, :-1])
    y = dml.Tensor(windows[:, 1:])

    ###

    embedding = dml.Embedding(len(chars), WIDTH)
    embedding.build((CONTEXT,), device="cpu")

    model = dml.Sequential(
        dml.TransformerEncoderLayer(WIDTH, 2, dim_feedforward=32, dropout=0.0),
        dml.Linear(len(chars)),
    )
    model.build((CONTEXT, WIDTH))

    ###

    angles = np.arange(CONTEXT)[:, None] / 10000**(np.arange(0, WIDTH, 2)/WIDTH)
    positions = np.empty((CONTEXT, WIDTH), dtype=np.float32)
    positions[:, 0::2] = np.sin(angles)
    positions[:, 1::2] = np.cos(angles)
    positions = dml.Tensor(positions)

    def logits(x):
        return model(embedding(x) + positions[:x.shape[1]], is_causal=True)

    ###

    optim = dml.AdamW([*embedding.parameters(), *model.parameters()], learning_rate=0.01)
    criterion = dml.CrossEntropyLoss()

    with dml.no_grad():
        before = criterion(y, logits(x)).item()

    ###

    for _ in range(STEPS):
        optim.zero_grad()
        loss = criterion(y, logits(x))
        loss.backward()
        optim.step()

    ###

    model.eval()
    text = [ids[ch] for ch in "the moon"]
    with dml.no_grad():
        after = criterion(y, logits(x)).item()
        for _ in range(27):
            prompt = dml.Tensor([text[-CONTEXT:]])
            text.append(int(logits(prompt).data[0, -1].argmax()))

    print(f"Training loss: {before:.3f} -> {after:.3f}")
    print("".join(chars[i] for i in text))

if __name__ == "__main__":
    main()

"""A small CNN for 8x8 digit images: NumPy training, power-of-two int8 quantisation, integer reference model."""
import numpy as np
from sklearn.datasets import load_digits

FILTERS = 8


def load(seed=0):
    """scikit-learn digits (1797 images, pixel values 0..16), split 75 / 25."""
    data = load_digits()
    order = np.random.default_rng(seed).permutation(len(data.target))
    x, y = data.images[order], data.target[order]
    n = int(0.75 * len(y))
    return x[:n], y[:n], x[n:], y[n:]


def windows(x):
    """All 3x3 patches: (batch, 6, 6, 9)."""
    return np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2)).reshape(len(x), 6, 6, 9)


def init(seed):
    rng = np.random.default_rng(seed)
    return {"wc": rng.normal(0, 0.3, (FILTERS, 9)), "bc": np.zeros(FILTERS),
            "wd": rng.normal(0, 0.1, (10, FILTERS * 9)), "bd": np.zeros(10)}


def forward(p, x):
    patches = windows(x / 16.0)
    z = np.einsum("nrck,fk->nfrc", patches, p["wc"]) + p["bc"][None, :, None, None]
    a = np.maximum(z, 0)
    blocks = a.reshape(len(x), FILTERS, 3, 2, 3, 2).transpose(0, 1, 2, 4, 3, 5).reshape(len(x), FILTERS, 3, 3, 4)
    pooled = blocks.max(-1)
    flat = pooled.reshape(len(x), -1)
    return flat @ p["wd"].T + p["bd"], (patches, z, blocks, pooled, flat)


def loss_and_gradients(p, x, y):
    logits, (patches, z, blocks, pooled, flat) = forward(p, x)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    n = len(y)
    loss = -np.mean(np.log(prob[np.arange(n), y] + 1e-12))
    d = prob.copy()
    d[np.arange(n), y] -= 1
    d /= n
    grads = {"wd": d.T @ flat, "bd": d.sum(0)}
    dpool = (d @ p["wd"]).reshape(pooled.shape)
    winner = np.eye(4)[blocks.argmax(-1)]                   # gradient flows to the maximum only
    da = (dpool[..., None] * winner).reshape(n, FILTERS, 3, 3, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, FILTERS, 6, 6)
    dz = da * (z > 0)
    grads["wc"] = np.einsum("nfrc,nrck->fk", dz, patches)
    grads["bc"] = dz.sum((0, 2, 3))
    return loss, grads


def train(x, y, epochs=60, batch=32, rate=0.01, seed=0):
    p = init(seed)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    rng, step = np.random.default_rng(seed), 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            _, g = loss_and_gradients(p, x[idx], y[idx])
            step += 1
            for k in p:                                     # Adam with a little weight decay
                grad = g[k] + 1e-3 * p[k]
                m[k] = 0.9 * m[k] + 0.1 * grad
                s[k] = 0.999 * s[k] + 0.001 * grad ** 2
                p[k] -= rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
    return p


def accuracy(logits, y):
    return float(np.mean(logits.argmax(1) == y))


def quantise(p, calibration, bits=8):
    """Symmetric weights with power-of-two scales, unsigned activations, one shift between layers."""
    limit = 2 ** (bits - 1) - 1

    def exponent(w):
        return int(np.floor(np.log2(limit / np.abs(w).max())))

    fw, fv = exponent(p["wc"]), exponent(p["wd"])
    peak = forward(p, calibration)[1][3].max()
    top = 255                                                # activations stay 8-bit for every weight width
    fa = int(np.floor(np.log2(top / peak)))                  # activation fraction bits
    shift = max(fw + 4 - fa, 0)                              # input pixels have 4 fraction bits
    fa = fw + 4 - shift
    return {"wc": np.clip(np.round(p["wc"] * 2.0 ** fw), -limit, limit).astype(int),
            "bc": np.round(p["bc"] * 2.0 ** (fw + 4)).astype(int),
            "wd": np.clip(np.round(p["wd"] * 2.0 ** fv), -limit, limit).astype(int),
            "bd": np.round(p["bd"] * 2.0 ** (fv + fa)).astype(int), "shift": shift, "top": top}


def forward_int(q, x):
    """Bit-exact model of the hardware: integers only."""
    patches = windows(x.astype(np.int64))
    z = np.einsum("nrck,fk->nfrc", patches, q["wc"]) + q["bc"][None, :, None, None]
    a = np.minimum(np.maximum(z, 0) >> q["shift"], q["top"])
    pooled = a.reshape(len(x), FILTERS, 3, 2, 3, 2).max((3, 5))
    return pooled.reshape(len(x), -1) @ q["wd"].T + q["bd"]

"""
Download MNIST and write four flat binary files for the C library.

Output files in data/:
  mnist_train_x.bin   60000 * 784 floats, row-major, normalized to [0, 1]
  mnist_train_y.bin   60000 *  10 floats, one-hot labels
  mnist_test_x.bin    10000 * 784 floats
  mnist_test_y.bin    10000 *  10 floats

Run from the project root:
    python3 data/prep_mnist.py
"""

import os
import gzip
import struct
import urllib.request
import numpy as np

# Mirror that consistently serves MNIST. The original Yann LeCun page is
# unreliable; this mirror is maintained by the fashion-mnist authors and
# serves the original MNIST files unmodified.
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def download(name, fname):
    path = os.path.join(DATA_DIR, fname)
    if os.path.exists(path):
        print(f"  {fname} already exists, skipping download")
        return path
    url = BASE + fname
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, path)
    return path


def load_images(path):
    """Read IDX-format image file. Returns (n, 784) float32 array in [0, 1]."""
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad magic in {path}: {magic}"
        buf = f.read(n * rows * cols)
    arr = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    arr = arr.reshape(n, rows * cols) / 255.0
    return arr


def load_labels(path, n_classes=10):
    """Read IDX-format label file. Returns (n, n_classes) one-hot float32."""
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad magic in {path}: {magic}"
        buf = f.read(n)
    labels = np.frombuffer(buf, dtype=np.uint8)
    one_hot = np.zeros((len(labels), n_classes), dtype=np.float32)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return one_hot


def main():
    print("preparing MNIST...")
    paths = {k: download(k, v) for k, v in FILES.items()}

    print("loading...")
    train_x = load_images(paths["train_images"])
    train_y = load_labels(paths["train_labels"])
    test_x  = load_images(paths["test_images"])
    test_y  = load_labels(paths["test_labels"])

    print(f"  train: {train_x.shape}  labels: {train_y.shape}")
    print(f"  test:  {test_x.shape}   labels: {test_y.shape}")

    print("writing binary files...")
    train_x.tofile(os.path.join(DATA_DIR, "mnist_train_x.bin"))
    train_y.tofile(os.path.join(DATA_DIR, "mnist_train_y.bin"))
    test_x.tofile(os.path.join(DATA_DIR, "mnist_test_x.bin"))
    test_y.tofile(os.path.join(DATA_DIR, "mnist_test_y.bin"))
    print("done.")


if __name__ == "__main__":
    main()

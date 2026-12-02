"""2-D convolution, ReLU and max-pooling from scratch."""

import numpy as np


def conv2d(img, kernel, stride=1, pad=0):
    img = np.pad(img, pad)
    k = kernel.shape[0]
    out_size = (img.shape[0] - k) // stride + 1
    out = np.zeros((out_size, out_size))
    for i in range(out_size):
        for j in range(out_size):
            patch = img[i * stride : i * stride + k, j * stride : j * stride + k]
            out[i, j] = np.sum(patch * kernel)  # the same 9 weights everywhere
    return out


def max_pool(x, size=2):
    h = x.shape[0] // size
    return x[: h * size, : h * size].reshape(h, size, h, size).max(axis=(1, 3))


img = np.zeros((8, 8))
img[:, 4:] = 1.0  # a vertical edge between columns 3 and 4
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
fmap = conv2d(img, sobel_x, pad=1)
print("feature map row 3:", fmap[3])
print("after ReLU + 2×2 max-pool:\n", max_pool(np.maximum(fmap, 0)))
assert fmap.shape == (8, 8) and fmap[3, 3] == 4 and fmap[3, 0] == 0

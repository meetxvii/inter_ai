"""Batch normalization from scratch: forward in training and inference mode."""

import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(5.0, 3.0, (64, 4))  # badly scaled features
gamma, beta = np.ones(4), np.zeros(4)
running_mean, running_var, momentum = np.zeros(4), np.ones(4), 0.1


def batchnorm_train(x):
    global running_mean, running_var
    mu, var = x.mean(0), x.var(0)
    running_mean = (1 - momentum) * running_mean + momentum * mu
    running_var = (1 - momentum) * running_var + momentum * var
    return gamma * (x - mu) / np.sqrt(var + 1e-5) + beta


def batchnorm_eval(x):
    return gamma * (x - running_mean) / np.sqrt(running_var + 1e-5) + beta


y = batchnorm_train(x)
print("train-mode output mean", y.mean(0).round(3), "std", y.std(0).round(3))
for _ in range(100):
    batchnorm_train(rng.normal(5.0, 3.0, (64, 4)))
print("running mean", running_mean.round(2), "(true mean 5.0)")
assert np.allclose(y.mean(0), 0, atol=1e-6) and np.allclose(y.std(0), 1, atol=1e-3)
assert np.allclose(batchnorm_eval(x).mean(0), 0, atol=1.0)

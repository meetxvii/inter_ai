"""DPO on a toy policy, checked against the closed-form RLHF optimum pi* ∝ ref * exp(r / beta)."""

import numpy as np

rewards = np.array([2.0, 1.0, 0.0, -0.5, -1.0, -2.0])  # six candidate replies
ref = np.array([0.615, 0.255, 0.05, 0.024, 0.029, 0.027])
ref = ref / ref.sum()
beta = 1.0


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# All unordered pairs, with Bradley-Terry preference probabilities q(i beats j)
pairs = [(i, j, 1 / (1 + np.exp(-(rewards[i] - rewards[j])))) for i in range(6) for j in range(i + 1, 6)]


def dpo_grad(theta):
    logp, g = np.log(softmax(theta)), np.zeros(6)
    for i, j, q in pairs:
        z = beta * ((logp[i] - np.log(ref[i])) - (logp[j] - np.log(ref[j])))
        dz = -(q - 1 / (1 + np.exp(-z)))  # dL/dz for the soft-label logistic loss
        g[i] += dz * beta  # d z / d theta = beta (e_i - e_j): the softmax terms cancel
        g[j] -= dz * beta
    return g / len(pairs)


theta = np.log(ref)
for _ in range(20000):
    theta -= 1.0 * dpo_grad(theta)

policy = softmax(theta)
closed_form = softmax(np.log(ref) + rewards / beta)
print(policy.round(3), closed_form.round(3))
assert np.allclose(policy, closed_form, atol=1e-3)  # DPO's optimum is the RLHF optimum

# Smaller beta: more reward, more drift from the reference
def kl(p, q):
    return float((p * np.log(p / q)).sum())


tight, loose = softmax(np.log(ref) + rewards / 2.0), softmax(np.log(ref) + rewards / 0.5)
assert rewards @ loose > rewards @ tight and kl(loose, ref) > kl(tight, ref)

"""The GAN game in 1-D with the closed-form optimal discriminator (NumPy).

For a fixed generator, the best discriminator is D*(x) = p_data / (p_data + p_g); plugging it
in, the generator's objective becomes 2·JSD(p_data, p_g) − log 4, minimised when p_g = p_data.
"""

import numpy as np

xs = np.linspace(-5, 5, 2001)
dx = xs[1] - xs[0]
gauss = lambda m, s: np.exp(-0.5 * ((xs - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
p_data = gauss(1.0, 0.5)


def value(mu):  # generator = shifted Gaussian; value of the game at the optimal D
    p_g = gauss(mu, 0.5)
    d = p_data / (p_data + p_g + 1e-300)
    return np.sum(p_data * np.log(d + 1e-300) + p_g * np.log(1 - d + 1e-300)) * dx


mus = np.linspace(-2, 3, 101)
best = mus[np.argmin([value(m) for m in mus])]
print(f"generator mean minimising the GAN objective: {best:.2f} (data mean 1.0); minimum value {min(value(m) for m in mus):.3f} = −log 4 = {-np.log(4):.3f}")
assert abs(best - 1.0) < 0.06 and abs(value(1.0) + np.log(4)) < 1e-3

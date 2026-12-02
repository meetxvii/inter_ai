import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "autoencoder-vae",
  title: "Autoencoders & VAE",
  family: "generative-rl-search",
  summary: "Compress data through a narrow bottleneck and rebuild it; the VAE makes the compressed space smooth and probabilistic so you can sample new data from it.",
  tags: ["autoencoder", "VAE", "latent space", "reparameterisation", "KL divergence", "generative model", "representation learning"],
  prereqs: ["mlp-backprop", "pca"],
  related: ["pca", "gan", "diffusion"],
  task: "generation",
  compute: "live",
  status: "rough",
  scenes: [{ id: "Bottleneck", title: "Squeeze through a bottleneck, then rebuild" }],
  cheatsheet: {
    time: { train: "Two networks (encoder + decoder), trained jointly", predict: "One encoder or decoder pass" },
    space: "Encoder + decoder parameters",
    equations: [
      "AE: $\\min \\|x - g(f(x))\\|^2$",
      "VAE ELBO: $\\mathbb E_{q(z|x)}[\\log p(x|z)] - \\beta\\,\\mathrm{KL}(q(z|x)\\,\\|\\,\\mathcal N(0, I))$",
      "Reparameterise: $z = \\mu + \\sigma \\odot \\epsilon$, $\\epsilon \\sim \\mathcal N(0, I)$",
      "$\\mathrm{KL} = \\tfrac12\\sum(\\mu^2 + \\sigma^2 - \\log\\sigma^2 - 1)$",
    ],
    hyperparams: [
      { name: "Latent size", effect: "Too small loses detail; too large lets the AE copy without learning structure." },
      { name: "β (KL weight)", effect: "Higher = smoother, more 'standard normal' latent space and blurrier reconstructions; β-VAE uses > 1 for disentangling." },
    ],
    assumptions: ["Data lies near a lower-dimensional manifold"],
    failureModes: ["Plain AEs have holes in latent space: random codes decode to garbage", "VAE samples are blurry (Gaussian likelihood)", "Posterior collapse: a strong decoder ignores z"],
    useWhen: ["Compression, denoising, anomaly detection (high reconstruction error)", "Learned latent spaces for downstream models (latent diffusion uses a VAE)"],
    avoidWhen: ["You need the sharpest samples (diffusion or GANs)"],
  },
  interview: [
    { level: "basic", q: "What does an autoencoder learn?", a: "An encoder that compresses the input into a small code and a decoder that reconstructs the input from it, trained to minimise reconstruction error. The bottleneck forces it to keep what matters." },
    { level: "basic", q: "How does an autoencoder relate to PCA?", a: "A linear autoencoder with squared error learns the same subspace as PCA. Non-linear encoders and decoders can learn curved manifolds PCA can't." },
    { level: "intermediate", q: "Why can't you sample new data from a plain autoencoder?", a: "Nothing forces its latent codes into a known shape: they can be scattered with gaps, so a random code may decode to nonsense. The VAE regularises codes toward N(0, I) so random draws land in well-trained regions." },
    { level: "intermediate", q: "What is the reparameterisation trick?", a: "Sampling z ~ N(μ, σ²) isn't differentiable in μ and σ. Writing z = μ + σε with ε ~ N(0, 1) moves the randomness into ε, so gradients flow through μ and σ by ordinary backprop." },
    { level: "advanced", q: "What is posterior collapse?", a: "A powerful decoder (e.g. autoregressive) can model the data without using z, so the KL term pushes q(z|x) to the prior and the latent carries no information. Fixes: KL annealing, free bits, weaker decoders." },
  ],
});

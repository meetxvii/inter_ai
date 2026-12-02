import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "gan",
  title: "Generative Adversarial Network",
  family: "generative-rl-search",
  summary: "Train a generator to fool a discriminator and the discriminator to catch it; at equilibrium the generator's samples look like the real data.",
  tags: ["GAN", "generative model", "adversarial training", "mode collapse", "discriminator", "generator"],
  prereqs: ["mlp-backprop", "loss-functions"],
  related: ["autoencoder-vae", "diffusion", "optimizers"],
  task: "generation",
  compute: "live",
  status: "rough",
  scenes: [{ id: "ForgerDetective", title: "A forger and a detective, improving together" }],
  cheatsheet: {
    time: { train: "Two networks updated alternately; often many thousands of steps", predict: "One generator pass per sample (fast)" },
    space: "Generator + discriminator",
    equations: [
      "$\\min_G \\max_D\\ \\mathbb E_x[\\log D(x)] + \\mathbb E_z[\\log(1 - D(G(z)))]$",
      "Non-saturating G loss: $-\\mathbb E_z[\\log D(G(z))]$",
      "Optimal D: $D^*(x) = p_{data}/(p_{data} + p_g)$",
      "WGAN: critic $f$, $\\mathbb E[f(x)] - \\mathbb E[f(G(z))]$ with Lipschitz $f$",
    ],
    hyperparams: [
      { name: "Learning rates (TTUR)", effect: "Often a faster discriminator than generator; Adam with β₁ = 0.5." },
      { name: "D steps per G step", effect: "Keep the discriminator useful but not overwhelming." },
      { name: "Regularisation", effect: "Spectral normalisation, gradient penalty (WGAN-GP) stabilise training." },
    ],
    assumptions: ["Both players are updated in balance"],
    failureModes: ["Mode collapse: generator covers one mode of the data", "Oscillation instead of convergence", "Vanishing generator gradients if D wins too easily (use the non-saturating loss)"],
    useWhen: ["Fast, sharp sample generation (StyleGAN for faces)", "Image-to-image translation, super-resolution"],
    avoidWhen: ["You need stable training and full mode coverage (diffusion models now dominate)"],
  },
  interview: [
    { level: "basic", q: "How does a GAN train?", a: "Two networks play a game. The discriminator learns to tell real samples from generated ones; the generator learns to produce samples the discriminator labels real. They're updated alternately." },
    { level: "intermediate", q: "Why use the non-saturating generator loss?", a: "Early on, the discriminator easily rejects fakes, so log(1 − D(G(z))) is flat and its gradient vanishes. Maximising log D(G(z)) instead gives strong gradients exactly when the generator is losing." },
    { level: "intermediate", q: "What is mode collapse?", a: "The generator produces only a few kinds of output (one mode of a multi-modal distribution) because that's enough to fool the current discriminator. Fixes include minibatch discrimination, unrolled GANs, WGAN losses and better architectures." },
    { level: "intermediate", q: "How are GANs evaluated?", a: "Usually with FID (Fréchet distance between Inception features of real and generated images) and precision/recall-style metrics for quality vs coverage; there's no likelihood to compute." },
    { level: "advanced", q: "Why have diffusion models largely replaced GANs?", a: "Diffusion training is a stable regression objective that covers all modes, scales well and conditions easily on text. GANs are still faster at sampling and used where speed matters (and in diffusion distillation)." },
  ],
});

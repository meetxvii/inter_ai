import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "diffusion",
  title: "Diffusion Models",
  family: "generative-rl-search",
  summary: "Learn to undo a gradual noising process; generate by starting from pure noise and denoising step by step.",
  tags: ["diffusion", "DDPM", "DDIM", "score matching", "denoising", "generative model", "Stable Diffusion"],
  prereqs: ["autoencoder-vae"],
  related: ["gan", "autoencoder-vae", "resnet"],
  task: "generation",
  compute: "live",
  status: "rough",
  scenes: [{ id: "NoiseAndBack", title: "Add noise step by step, then learn to remove it" }],
  cheatsheet: {
    time: { train: "One denoiser evaluation per random (x₀, t) pair", predict: "T denoiser passes per sample (≈20–1000; distillation brings it to 1–4)" },
    space: "One denoising network (often a U-Net or Transformer), shared across all t",
    equations: [
      "$x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1 - \\bar\\alpha_t}\\,\\epsilon$",
      "Training: $\\min\\ \\mathbb E\\,\\|\\epsilon - \\epsilon_\\theta(x_t, t)\\|^2$",
      "$\\hat x_0 = (x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon_\\theta)/\\sqrt{\\bar\\alpha_t}$",
      "Score: $\\nabla_{x}\\log p_t(x) = -\\epsilon/\\sqrt{1 - \\bar\\alpha_t}$",
      "CFG: $\\tilde\\epsilon = \\epsilon_\\varnothing + w(\\epsilon_c - \\epsilon_\\varnothing)$",
    ],
    hyperparams: [
      { name: "Noise schedule", effect: "Linear or cosine β_t; decides how quickly information is destroyed." },
      { name: "Sampler & steps", effect: "DDPM (stochastic, many steps), DDIM / DPM-Solver (deterministic, ~20–50 steps)." },
      { name: "Guidance scale w", effect: "Higher follows the prompt more closely at the cost of diversity." },
    ],
    assumptions: ["Enough data and compute to learn a good denoiser at every noise level"],
    failureModes: ["Slow sampling without fast samplers or distillation", "Can memorise and reproduce training images", "Over-guidance gives saturated, low-diversity samples"],
    useWhen: ["High-quality image, audio, video and molecule generation", "Text-to-image with conditioning"],
    avoidWhen: ["Real-time generation without a distilled model"],
  },
  interview: [
    { level: "basic", q: "What are the forward and reverse processes?", a: "The forward process adds a little Gaussian noise at each of T steps until the data is pure noise. A network learns the reverse: given a noisy sample and its step t, predict the noise (or the clean data) so it can be removed one step at a time." },
    { level: "basic", q: "What is the training objective?", a: "Pick a clean example, a random step t and Gaussian noise ε; form x_t in one shot; train the network to predict ε from (x_t, t) with mean squared error. A simple, stable regression." },
    { level: "intermediate", q: "DDPM vs DDIM?", a: "DDPM samples stochastically, adding fresh noise each reverse step, and needs many steps. DDIM uses the same trained model with a deterministic update, allowing far fewer steps and a fixed noise-to-image mapping." },
    { level: "intermediate", q: "What is classifier-free guidance?", a: "Train the model both with and without the condition (dropping the prompt sometimes). At sampling time, extrapolate from the unconditional toward the conditional prediction with scale w > 1 to follow the prompt more strongly." },
    { level: "advanced", q: "What does the optimal denoiser for a finite dataset do?", a: "E[x₀|x_t] is a softmax-weighted average of the training points, so sampling with it reproduces training examples exactly (memorisation). Real networks generalise because they can't represent that function perfectly: their smoothness is what creates new samples." },
    { level: "advanced", q: "What is latent diffusion?", a: "Run diffusion in the compressed latent space of a pre-trained autoencoder instead of on pixels (Stable Diffusion). Much cheaper, and the VAE decoder restores detail." },
  ],
});

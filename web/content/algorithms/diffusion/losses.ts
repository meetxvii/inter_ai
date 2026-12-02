import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "A diffusion model is trained by **denoising**: add noise $x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon$, and regress what was added. Whether the network predicts $\\epsilon$, $x_0$ or $v$, the loss is an MSE, but each choice weights the timesteps differently. That weighting decides which noise levels the model gets good at. Sample quality is then measured on generated samples (FID) or by likelihood (bits per dimension).",
  tryThis:
    "Drag **t** toward 1000: ε-prediction's weight on x₀ error falls by orders of magnitude, and a unit ε error turns into a huge x₀ error. Compare **v-prediction**, whose weight never drops below 1. Switch to the linear schedule and set t = 600: ᾱ is already about 0.03 (cosine: about 0.34), so the linear schedule spends many late steps on nearly pure noise, which is why the cosine schedule was introduced.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      blurb: "SNR$(t) = \\bar\\alpha_t / (1 - \\bar\\alpha_t)$. Every row is an MSE; the rows differ in what is predicted and how timesteps are weighted.",
      entries: [
        {
          id: "eps-mse",
          name: "ε-prediction MSE (DDPM \"simple\" loss)",
          formula: "$\\mathbb E_{t, x_0, \\epsilon}\\,\\lVert \\epsilon - \\epsilon_\\theta(x_t, t)\\rVert^2$",
          what: "Ho et al.'s simplified objective: drop the ELBO's per-timestep weights and predict the noise. In x₀ terms it weights each timestep by SNR$(t)$.",
          pros: ["Simple, stable, excellent sample quality", "Targets have unit variance at every $t$"],
          cons: ["Over-weights low-noise steps; at high noise a small ε error is a big x₀ error", "Not a tight likelihood bound"],
          standard: true,
        },
        {
          id: "x0-mse",
          name: "x₀-prediction MSE",
          formula: "$\\lVert x_0 - \\hat x_\\theta(x_t, t)\\rVert^2$",
          what: "Predict the clean sample directly: uniform weight in x₀ space.",
          pros: ["Directly interpretable; good at very high noise"],
          cons: ["Blurry, mean-like predictions at high noise (MSE optimum = posterior mean)", "Under-weights fine detail at low noise"],
        },
        {
          id: "v-mse",
          name: "v-prediction MSE",
          formula: "$v = \\sqrt{\\bar\\alpha_t}\\,\\epsilon - \\sqrt{1-\\bar\\alpha_t}\\,x_0$,  $\\lVert v - v_\\theta\\rVert^2$",
          what: "Predicts a rotation of (ε, x₀) (Salimans & Ho, 2022). Its weight in x₀ terms is $1 + \\text{SNR}$, never below 1.",
          pros: ["Well-behaved at both ends of the schedule", "Standard for distillation and few-step samplers"],
          cons: ["Slightly less intuitive target"],
        },
        {
          id: "min-snr",
          name: "Min-SNR-γ weighting",
          formula: "$w(t) = \\min(\\text{SNR}(t), \\gamma)$ in x₀ terms",
          what: "Caps the weight of easy, low-noise steps so they don't dominate the gradient (Hang et al., 2023, γ = 5). Speeds up convergence.",
          pros: ["Faster training, balanced across timesteps"],
          cons: ["One more hyperparameter"],
        },
        {
          id: "vlb",
          name: "Variational bound (ELBO) / hybrid loss",
          formula: "$L_{\\text{vlb}} = \\sum_t \\mathrm{KL}\\big(q(x_{t-1}|x_t, x_0)\\,\\Vert\\, p_\\theta(x_{t-1}|x_t)\\big) + \\dots$",
          what: "The true likelihood bound. Improved DDPM mixes it into the simple loss to learn the reverse-process variances.",
          pros: ["Gives log-likelihoods (bits/dim)", "Learns variances, enabling fewer sampling steps"],
          cons: ["High-variance gradients; needs importance sampling over $t$"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "fid-diffusion",
          name: "FID",
          formula: "$\\lVert\\mu_r - \\mu_g\\rVert^2 + \\operatorname{tr}(\\Sigma_r + \\Sigma_g - 2(\\Sigma_r\\Sigma_g)^{1/2})$",
          what: "The headline sample-quality number for image diffusion models, typically on 50k samples.",
          pros: ["Captures fidelity and diversity together"],
          cons: ["Biased at small sample sizes; tied to Inception features"],
          standard: true,
        },
        {
          id: "bpd",
          name: "Negative log-likelihood (bits/dim)",
          formula: "$\\frac{-\\log_2 p(x)}{D}$",
          what: "Likelihood via the ELBO or the probability-flow ODE. Good likelihood and good FID don't always coincide.",
          pros: ["Principled; comparable with other likelihood models"],
          cons: ["Dominated by imperceptible detail"],
        },
        {
          id: "clip-score",
          name: "CLIP score (text-to-image)",
          formula: "$\\cos\\big(E_{\\text{img}}(x),\\ E_{\\text{text}}(c)\\big)$",
          what: "How well an image matches its prompt, judged by CLIP embeddings. Reported against FID as guidance scale varies.",
          pros: ["Measures prompt adherence"],
          cons: ["Inherits CLIP's biases; can be gamed"],
        },
        {
          id: "nfe",
          name: "Sampling steps (NFE) at fixed quality",
          formula: "FID vs number of network evaluations",
          what: "Diffusion's practical cost: how many denoising steps a sampler needs (DDPM about 1000, DDIM and DPM-Solver about 20–50, distilled models 1–4).",
          pros: ["Captures the speed–quality trade-off"],
          cons: ["Depends on the sampler as much as on the model"],
        },
      ],
    },
  ],
});

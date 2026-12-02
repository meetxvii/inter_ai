import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "An autoencoder minimises a **reconstruction loss**; a VAE adds a **KL term** that keeps the latent code close to the prior. Together they form the negative ELBO. The reconstruction loss decides what \"looks right\" (MSE blurs, L1 keeps edges, BCE suits binary pixels), and the KL weight β decides how much information the latent may carry: the rate–distortion trade-off.",
  tryThis:
    "In **β and the rate**, raise β past $1/\\sigma^2$: the rate drops to exactly 0 and distortion to 1. The latent carries nothing: posterior collapse. In **Blur**, set the two outcomes to 50/50: the MSE-optimal output is a grey average of both images, which matches neither.",
  groups: [
    {
      title: "Training objective (negative ELBO) and its pieces",
      kind: "objective",
      entries: [
        {
          id: "neg-elbo",
          name: "Negative ELBO",
          formula: "$-\\mathbb E_{q(z|x)}[\\log p(x|z)] + \\mathrm{KL}\\big(q(z|x)\\,\\Vert\\,p(z)\\big)$",
          what: "An upper bound on $-\\log p(x)$. The first term is reconstruction, the second the cost of encoding $x$ into $z$. Trained with the reparameterisation trick $z = \\mu + \\sigma\\epsilon$.",
          pros: ["Principled likelihood bound; gives a generative model, not just a compressor", "Smooth, sample-able latent space"],
          cons: ["Bound can be loose", "Prone to posterior collapse with powerful decoders"],
          standard: true,
        },
        {
          id: "mse-recon",
          name: "MSE reconstruction (Gaussian decoder)",
          formula: "$\\frac{1}{2\\sigma^2}\\lVert x - \\hat x\\rVert^2 + \\text{const}$",
          what: "Gaussian likelihood with fixed variance $\\sigma^2$. Its optimum is the conditional **mean**, so when several outputs are plausible it averages them into blur. $\\sigma^2$ silently sets the balance against the KL term.",
          pros: ["Simple, smooth, standard for real-valued data"],
          cons: ["Blurry outputs for multimodal targets", "Arbitrary $\\sigma^2$ acts like a hidden β"],
        },
        {
          id: "bce-recon",
          name: "BCE reconstruction (Bernoulli decoder)",
          formula: "$-\\sum_j [x_j \\log \\hat x_j + (1-x_j)\\log(1 - \\hat x_j)]$",
          what: "For binary or [0, 1] pixels (MNIST). Strong gradients for confidently wrong pixels.",
          pros: ["Correct likelihood for binary data"],
          cons: ["Technically wrong for continuous grey levels (not normalised)", "Still averages modes, like MSE"],
        },
        {
          id: "l1-recon",
          name: "L1 reconstruction (Laplace decoder)",
          formula: "$\\sum_j |x_j - \\hat x_j|$",
          what: "Optimum is the per-pixel **median**, which keeps edges crisper than the mean.",
          pros: ["Less blur, robust to outlier pixels"],
          cons: ["Median of each pixel separately can still mix modes", "Kink at 0"],
        },
        {
          id: "beta-kl",
          name: "β-weighted KL (β-VAE)",
          formula: "$\\text{recon} + \\beta\\,\\mathrm{KL}(q(z|x)\\Vert p(z))$",
          what: "β > 1 squeezes the information in $z$ (often more disentangled factors); β < 1 favours reconstruction. KL annealing ramps β from 0 to avoid early collapse.",
          pros: ["Explicit knob on the rate–distortion trade-off"],
          cons: ["Large β leads to posterior collapse (the latent is ignored)"],
        },
        {
          id: "perceptual",
          name: "Perceptual / adversarial reconstruction",
          formula: "$\\lVert \\phi(x) - \\phi(\\hat x)\\rVert^2$ (+ GAN loss)",
          what: "Compare features of a pretrained network $\\phi$ instead of pixels (VQGAN, Stable Diffusion's autoencoder) to keep textures sharp.",
          pros: ["Much sharper, more realistic reconstructions"],
          cons: ["No longer a likelihood", "Needs a pretrained network or a discriminator"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "recon-error",
          name: "Reconstruction error (MSE / PSNR)",
          formula: "$\\text{PSNR} = 10\\log_{10}\\frac{\\text{MAX}^2}{\\text{MSE}}$",
          what: "How faithfully inputs come back, in dB for images.",
          pros: ["Simple, standard"],
          cons: ["Rewards blur; disagrees with human judgement"],
          standard: true,
        },
        {
          id: "rate-kl",
          name: "Rate (KL in nats) and active units",
          formula: "$\\mathbb E_x\\,\\mathrm{KL}(q(z|x)\\Vert p(z))$ ,  $\\#\\{j : \\operatorname{Var}_x \\mathbb E[z_j|x] > 0.01\\}$",
          what: "How much information the latent carries, and how many latent dimensions are actually used. A rate near 0 means posterior collapse.",
          pros: ["Detects collapse immediately"],
          cons: ["High rate isn't automatically good (memorisation)"],
        },
        {
          id: "elbo-nll",
          name: "ELBO / importance-weighted NLL",
          formula: "$\\log p(x) \\ge \\mathbb E_{z_{1..K}}\\log \\frac1K\\sum_k \\frac{p(x, z_k)}{q(z_k|x)}$",
          what: "Test log-likelihood bound in nats or bits per dimension; the importance-weighted bound tightens as $K$ grows.",
          pros: ["Comparable likelihood numbers across models"],
          cons: ["Weakly related to sample quality"],
        },
        {
          id: "ssim-lpips",
          name: "SSIM / LPIPS / FID",
          formula: "$\\text{SSIM} = \\frac{(2\\mu_x\\mu_y + c_1)(2\\sigma_{xy} + c_2)}{(\\mu_x^2 + \\mu_y^2 + c_1)(\\sigma_x^2 + \\sigma_y^2 + c_2)}$",
          what: "Structural (SSIM) and learned perceptual (LPIPS) similarity for reconstructions; FID for samples.",
          pros: ["Track perceived quality better than MSE"],
          cons: ["Each has its own blind spots"],
        },
      ],
    },
  ],
});

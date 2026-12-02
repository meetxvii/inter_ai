import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "A GAN has two losses in a game: the discriminator's and the generator's. The original minimax game corresponds to minimising Jensen–Shannon divergence, but its generator loss **saturates** when the discriminator wins early, so practice swapped in the non-saturating loss, then least squares, Wasserstein and hinge variants. Each changes the gradient the generator receives, not just a number.",
  tryThis:
    "Compare **Minimax** with **Non-saturating**: same equilibrium, but at iteration 100 the minimax generator is still far from the data, because its gradient starts small when the discriminator easily rejects fakes. Then raise the discriminator learning rate to 0.1 and watch least squares diverge.",
  groups: [
    {
      title: "Adversarial losses",
      kind: "objective",
      blurb: "$D$ = discriminator probability, $h$ = critic score, $x$ = real, $G(z)$ = fake.",
      entries: [
        {
          id: "minimax-gan",
          name: "Minimax (original GAN)",
          formula: "$\\min_G \\max_D\\ \\mathbb E\\log D(x) + \\mathbb E\\log(1 - D(G(z)))$",
          what: "At the optimal $D$ the generator minimises $2\\,\\mathrm{JS}(p_{\\text{data}} \\Vert p_G) - \\log 4$. The generator's term $\\log(1 - D(G(z)))$ is flat when $D(G(z)) \\approx 0$.",
          pros: ["Clean theory: JS divergence at the optimum"],
          cons: ["Vanishing generator gradient early in training", "JS is constant for non-overlapping supports"],
        },
        {
          id: "nonsat-gan",
          name: "Non-saturating GAN",
          formula: "$L_G = -\\mathbb E \\log D(G(z))$",
          what: "Same fixed point, but the generator maximises $\\log D$ instead of minimising $\\log(1-D)$, giving strong gradients when fakes are easily spotted. The default in practice (e.g. StyleGAN, with regularisers).",
          pros: ["Strong early gradients", "Simple change"],
          cons: ["Still prone to mode collapse and instability"],
          standard: true,
        },
        {
          id: "lsgan",
          name: "Least-squares GAN",
          formula: "$L_D = \\tfrac12(h(x) - 1)^2 + \\tfrac12 h(G(z))^2$,  $L_G = \\tfrac12(h(G(z)) - 1)^2$",
          what: "Replaces log loss with squared error, which penalises fakes even when they are on the correct side of the boundary (a Pearson χ² divergence).",
          pros: ["Non-vanishing gradients", "Often more stable than the log-loss GAN"],
          cons: ["Quadratic penalties can blow up with a large learning rate"],
        },
        {
          id: "wgan",
          name: "Wasserstein GAN",
          formula: "$\\min_G \\max_{\\lVert h\\rVert_L \\le 1}\\ \\mathbb E\\, h(x) - \\mathbb E\\, h(G(z))$",
          what: "The critic estimates the Earth-Mover distance, which stays informative even when distributions don't overlap. Needs a Lipschitz constraint: weight clipping (here) or a gradient penalty (WGAN-GP).",
          pros: ["Meaningful loss curve that tracks sample quality", "Gradients even for disjoint supports"],
          cons: ["Clipping limits capacity; gradient penalty is costly", "Usually needs several critic steps per generator step"],
        },
        {
          id: "hinge-gan",
          name: "Hinge GAN",
          formula: "$L_D = \\mathbb E\\max(0, 1 - h(x)) + \\mathbb E\\max(0, 1 + h(G(z)))$,  $L_G = -\\mathbb E\\, h(G(z))$",
          what: "Margin loss for the discriminator, linear for the generator. Used by SAGAN and BigGAN with spectral normalisation.",
          pros: ["Stable at scale with spectral norm"],
          cons: ["Discriminator ignores samples beyond the margin"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "fid",
          name: "Fréchet Inception Distance",
          formula: "$\\lVert \\mu_r - \\mu_g\\rVert^2 + \\operatorname{tr}\\big(\\Sigma_r + \\Sigma_g - 2(\\Sigma_r\\Sigma_g)^{1/2}\\big)$",
          what: "Distance between Gaussians fitted to Inception features of real and generated images. Lower is better; sensitive to both quality and diversity. The lab uses its 1-D form on the samples themselves.",
          pros: ["The standard image-GAN metric", "Penalises mode collapse"],
          cons: ["Biased with few samples (use 50k)", "Depends on Inception's features; Gaussian assumption"],
          standard: true,
        },
        {
          id: "inception-score",
          name: "Inception Score",
          formula: "$\\exp\\big(\\mathbb E_x\\, \\mathrm{KL}(p(y|x)\\,\\Vert\\, p(y))\\big)$",
          what: "High when each sample is confidently one class and all classes appear.",
          pros: ["No real data needed"],
          cons: ["Ignores the real distribution", "Fooled by memorising one image per class"],
        },
        {
          id: "precision-recall-gan",
          name: "Precision and recall for distributions",
          formula: "precision = fraction of fakes on the real manifold; recall = fraction of reals covered",
          what: "Separates fidelity (precision) from diversity (recall), which FID folds into one number.",
          pros: ["Diagnoses mode collapse (low recall) vs poor quality (low precision)"],
          cons: ["Depends on the k-NN manifold estimate"],
        },
        {
          id: "loss-curves-gan",
          name: "Discriminator / generator loss curves",
          formula: "$L_D(t)$, $L_G(t)$",
          what: "For standard GANs these oscillate and say little about quality. For WGAN the critic's estimate of the distance does correlate with quality.",
          pros: ["Spot divergence and a discriminator that has won outright"],
          cons: ["Not a quality metric (except WGAN's critic value)"],
        },
      ],
    },
  ],
});

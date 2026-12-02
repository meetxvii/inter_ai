import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "An optimizer never sees \"the loss\", only gradients of it. So the **shape** of the loss decides which optimizer wins: ill-conditioned valleys reward momentum and per-parameter scaling, kinks punish large steps, saddles trap plain gradient descent, and some losses have no minimum at all. The same optimizer, given a different loss landscape, behaves completely differently.",
  tryThis:
    "Select **Kinked (L1)**: the gradient never shrinks near the minimum, so every fixed-step optimizer keeps bouncing and none settles within the tolerance. On **Ravine**, raise the learning rate to ×1.25: Nesterov diverges while plain SGD and heavy-ball momentum still converge (Nesterov has the tighter stability limit). On **Logistic, separable** the weights never stop growing, and plain SGD is still above tolerance after 300 steps.",
  groups: [
    {
      title: "Loss landscapes an optimizer must handle",
      kind: "objective",
      blurb: "Each surface is a classic stand-in for a property of real training losses.",
      entries: [
        {
          id: "ill-conditioned",
          name: "Ill-conditioned quadratic (ravine)",
          formula: "$f(w) = \\tfrac12 w^\\top H w,\\ \\ \\kappa = \\lambda_{\\max}/\\lambda_{\\min} \\gg 1$",
          what: "Steep in one direction, flat in another. Plain GD must use $\\eta < 2/\\lambda_{\\max}$ and then crawls along the flat direction: about $\\kappa$ steps per factor of $e$.",
          pros: ["Locally, every smooth loss looks like this, so it's the main model for convergence analysis"],
          cons: ["Plain SGD zig-zags; needs momentum, preconditioning or Adam-style scaling", "Unnormalised input features create it"],
          standard: true,
        },
        {
          id: "nonconvex-valley",
          name: "Curved valley (Rosenbrock)",
          formula: "$(1 - x)^2 + b\\,(y - x^2)^2$",
          what: "A narrow, curving, nearly flat valley: finding it is easy, following it to the minimum is hard.",
          pros: ["Tests whether an optimizer can follow curvature"],
          cons: ["Fixed-direction momentum overshoots the bends"],
        },
        {
          id: "saddle-point",
          name: "Saddle point",
          formula: "$\\tfrac12 x^2 + \\tfrac14 y^4 - y^2$",
          what: "Gradient is zero but it isn't a minimum. High-dimensional neural losses have far more saddles than bad local minima.",
          pros: ["Shows why gradient noise and momentum help escape"],
          cons: ["Exact GD started on the stable manifold stalls for a long time"],
        },
        {
          id: "nonsmooth",
          name: "Non-smooth (kinks: L1, hinge, ReLU)",
          formula: "$|x| + 2|y|$",
          what: "The gradient doesn't shrink near the minimum, it just flips sign. Fixed-step methods bounce around the kink.",
          pros: ["Real losses (MAE, hinge, L1 penalties, ReLU nets) have kinks"],
          cons: ["Needs decaying step sizes, proximal steps or adaptive methods to settle"],
        },
        {
          id: "no-minimum",
          name: "Unbounded below / no minimiser (separable logistic)",
          formula: "$\\sum_i \\log(1 + e^{-y_i w^\\top x_i}) \\to 0$ as $\\lVert w\\rVert \\to \\infty$",
          what: "On separable data, logistic loss has no finite minimiser. GD's direction converges to the max-margin solution while the norm grows like $\\log t$.",
          pros: ["Explains implicit regularisation of GD toward max-margin solutions"],
          cons: ["Loss never reaches 0; tolerance-based stopping never triggers", "Needs weight decay or early stopping"],
        },
      ],
    },
    {
      title: "Metrics for comparing optimizers",
      kind: "metric",
      entries: [
        {
          id: "loss-curve",
          name: "Training loss vs steps (or wall-clock)",
          formula: "$f(w_t)$ for $t = 0, 1, \\dots$",
          what: "The basic learning curve, ideally on a log scale and against compute or time, not just steps.",
          pros: ["Shows speed, plateaus and divergence"],
          cons: ["Different optimizers' best learning rates differ; compare tuned runs"],
          standard: true,
        },
        {
          id: "steps-to-tolerance",
          name: "Steps to tolerance",
          formula: "$\\min\\{t : f(w_t) - f^\\ast < \\epsilon\\}$",
          what: "How long until the loss is within $\\epsilon$ of the optimum $f^\\ast$. Undefined when $f^\\ast$ isn't reached (kinks with fixed steps, no-minimum losses).",
          pros: ["One number per run", "Matches convergence theory"],
          cons: ["Needs $f^\\ast$", "Sensitive to $\\epsilon$"],
        },
        {
          id: "gradient-norm-opt",
          name: "Gradient norm",
          formula: "$\\lVert \\nabla f(w_t) \\rVert$",
          what: "First-order stationarity. Small gradient means a minimum, a saddle or a plateau, which the norm alone can't tell apart.",
          pros: ["Available without knowing $f^\\ast$", "Spikes flag instability"],
          cons: ["Zero at saddles too", "Doesn't shrink at kinks"],
        },
        {
          id: "generalisation-gap",
          name: "Validation loss / generalisation gap",
          formula: "$f_{\\text{val}}(w_t) - f_{\\text{train}}(w_t)$",
          what: "In ML the goal is low *test* loss. Optimizers that reach the same training loss can land in sharper or flatter regions that generalise differently.",
          pros: ["The metric that matters for ML"],
          cons: ["Needs a validation set; noisy"],
        },
      ],
    },
  ],
});

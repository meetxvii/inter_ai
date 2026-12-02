import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "svm",
  title: "Support Vector Machine",
  family: "classic-ml",
  summary: "Find the boundary with the widest possible margin; only the points on the margin (support vectors) decide where it goes.",
  tags: ["classification", "max margin", "kernel trick", "RBF", "hinge loss", "support vectors"],
  prereqs: ["logistic-regression"],
  related: ["logistic-regression", "knn", "perceptron"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "MaxMargin", title: "The widest street: why only the support vectors matter" }],
  cheatsheet: {
    time: { train: "Kernel SVM ~$O(n^2)$ to $O(n^3)$; linear SVM $O(nd)$ per epoch", predict: "$O(n_{sv} \\cdot d)$ (kernel) or $O(d)$ (linear)" },
    space: "$O(n_{sv})$ support vectors; kernel cache up to $O(n^2)$",
    equations: [
      "$\\min_{w,b}\\ \\tfrac12\\|w\\|^2 + C\\sum_i \\max(0,\\ 1 - y_i(w^\\top x_i + b))$",
      "Margin width $= 2 / \\|w\\|$",
      "$f(x) = \\sum_i \\alpha_i y_i K(x_i, x) + b$, with $0 \\le \\alpha_i \\le C$",
      "RBF: $K(x, x') = \\exp(-\\gamma\\|x - x'\\|^2)$",
    ],
    hyperparams: [
      { name: "C", effect: "Large C: few margin violations, narrow margin, risk of overfitting. Small C: wider, softer margin." },
      { name: "γ (RBF)", effect: "How far one point's influence reaches. Large γ: tiny bumps around each point (overfit). Small γ: nearly linear." },
      { name: "Kernel", effect: "Linear for high-dimensional sparse data (text); RBF as the general default; polynomial occasionally." },
    ],
    assumptions: ["Features are scaled (distances and dot products drive everything)", "Classes are roughly separable in some feature space"],
    failureModes: [
      "Unscaled features break the kernel",
      "Training time grows quickly beyond ~100k rows (kernel SVM)",
      "No native probabilities (Platt scaling is bolted on)",
      "C and γ must be tuned together",
    ],
    useWhen: ["Small to medium datasets with a clear margin", "High-dimensional sparse data (linear SVM)", "You want a robust boundary set by a few points"],
    avoidWhen: ["Millions of rows (use linear models or boosting)", "You need well-calibrated probabilities"],
  },
  interview: [
    {
      level: "basic",
      q: "What is the margin, and why maximise it?",
      a: "The distance from the boundary to the nearest training points, on both sides. A wide margin leaves room for new points to vary without crossing the boundary, which gives better generalisation (and a convex problem with a unique solution).",
    },
    {
      level: "basic",
      q: "What are support vectors?",
      a: "The training points on or inside the margin, i.e. with non-zero dual weight α. The boundary depends only on them: delete any other point and the solution doesn't change.",
    },
    {
      level: "intermediate",
      q: "What does C control?",
      a: "The price of margin violations in the soft-margin objective. Large C tolerates few violations, giving a narrow margin that bends to fit outliers. Small C accepts more violations for a wider, smoother margin.",
    },
    {
      level: "intermediate",
      q: "Explain the kernel trick.",
      a: "The dual problem uses the data only through dot products $x_i^\\top x_j$. Replace them with a kernel $K(x_i, x_j)$ that equals a dot product in some (possibly infinite-dimensional) feature space, and you get a linear separator there, i.e. a non-linear boundary here, without ever computing the features.",
    },
    {
      level: "intermediate",
      q: "SVM vs logistic regression?",
      a: "Both are linear classifiers with convex losses. Hinge loss ignores points beyond the margin, so SVM depends on a few support vectors; logistic loss never quite reaches zero and gives calibrated probabilities. With kernels SVM is more flexible; on huge data logistic regression is cheaper.",
    },
    {
      level: "advanced",
      q: "How do γ and C interact for an RBF SVM?",
      a: "γ sets how local each support vector's influence is; C sets how hard the fit tries. High γ with high C gives islands around individual points (overfitting); low γ with low C is nearly linear and may underfit. Tune them together on a log grid with cross-validation.",
    },
  ],
});

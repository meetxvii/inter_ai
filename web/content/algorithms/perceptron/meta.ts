import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "perceptron",
  title: "Perceptron",
  family: "nn-fundamentals",
  summary: "The original neuron: a weighted sum and a hard threshold, nudged toward every example it gets wrong.",
  tags: ["linear classifier", "online learning", "neuron", "linear separability"],
  prereqs: [],
  related: ["logistic-regression", "svm", "mlp-backprop"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "PerceptronRule", title: "Mistakes pull the boundary until every point is on the right side" }],
  cheatsheet: {
    time: { train: "$O(d)$ per sample, over many epochs", predict: "$O(d)$" },
    space: "$O(d)$",
    equations: ["$\\hat y = \\operatorname{sign}(w^\\top x + b)$", "If $y_i(w^\\top x_i + b) \\le 0$: $w \\leftarrow w + \\eta\\, y_i x_i$, $b \\leftarrow b + \\eta\\, y_i$", "Mistakes $\\le (R/\\gamma)^2$ on separable data"],
    hyperparams: [
      { name: "Learning rate η", effect: "Only rescales w when starting from zero; the boundary sequence is the same." },
      { name: "Epochs / order", effect: "Online updates depend on the order samples arrive in." },
    ],
    assumptions: ["Classes are linearly separable (for convergence)"],
    failureModes: ["Never converges on non-separable data (XOR): it cycles forever", "No probabilities and no margin: any separating line is accepted"],
    useWhen: ["Teaching the neuron", "Streaming linear classification (averaged perceptron)"],
    avoidWhen: ["You need probabilities or a robust margin (logistic regression, SVM)"],
  },
  interview: [
    { level: "basic", q: "What is the perceptron update rule?", a: "For a misclassified sample, add $\\eta y_i x_i$ to the weights (and $\\eta y_i$ to the bias). Correctly classified samples change nothing." },
    { level: "basic", q: "Why can't a single perceptron learn XOR?", a: "Its decision boundary is a single line (hyperplane), and no line separates XOR's classes. You need a hidden layer, i.e. an MLP." },
    { level: "intermediate", q: "What does the perceptron convergence theorem say?", a: "If the data is linearly separable with margin γ and points lie within radius R, the perceptron makes at most $(R/\\gamma)^2$ mistakes, then stops. It says nothing about non-separable data." },
    { level: "intermediate", q: "Perceptron vs logistic regression?", a: "Both are linear. The perceptron uses a hard threshold and only learns from mistakes; logistic regression uses a sigmoid, learns from every sample in proportion to its error, and outputs probabilities." },
    { level: "advanced", q: "How does the perceptron relate to hinge loss and SVMs?", a: "The perceptron is stochastic gradient descent on $\\max(0, -y\\,w^\\top x)$, a hinge with zero margin. Requiring a margin of 1 and adding L2 regularisation turns it into a linear SVM." },
  ],
});

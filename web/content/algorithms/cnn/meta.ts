import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "cnn",
  title: "Convolutional Neural Network",
  family: "deep-architectures",
  summary: "Slide small learned filters across an image so the same feature detector is reused everywhere, then stack layers to build up from edges to objects.",
  tags: ["convolution", "kernel", "feature map", "pooling", "stride", "padding", "computer vision"],
  prereqs: ["mlp-backprop"],
  related: ["resnet", "batch-norm", "transformer"],
  task: "image",
  compute: "live",
  status: "rough",
  scenes: [{ id: "SlidingKernel", title: "A kernel slides and lights up the edges" }],
  cheatsheet: {
    time: { train: "$O(H W k^2 C_{in} C_{out})$ per layer", predict: "same" },
    space: "$k^2 C_{in} C_{out}$ weights per layer, independent of image size",
    equations: [
      "$y_{i,j} = \\sum_{u,v} K_{u,v}\\, x_{i\\cdot s + u,\\ j\\cdot s + v} + b$",
      "Output size $= \\lfloor (n + 2p - k)/s \\rfloor + 1$",
      "'Same' padding for odd k, s = 1: $p = (k-1)/2$",
      "Receptive field grows by $(k-1)\\cdot\\prod(\\text{strides})$ per layer",
    ],
    hyperparams: [
      { name: "Kernel size", effect: "3×3 stacks are standard: two 3×3 layers see 5×5 with fewer weights." },
      { name: "Stride / pooling", effect: "Downsample to grow the receptive field and save compute." },
      { name: "Channels", effect: "Number of feature detectors per layer; typically doubles when resolution halves." },
    ],
    assumptions: ["Local patterns matter and can appear anywhere (translation equivariance)"],
    failureModes: ["Small receptive field misses global context", "Not rotation- or scale-invariant without augmentation", "Pooling discards precise positions"],
    useWhen: ["Images, audio spectrograms, any grid-structured data", "Limited data: the built-in inductive bias helps"],
    avoidWhen: ["Data without grid structure", "Very large datasets where Vision Transformers may win"],
  },
  interview: [
    { level: "basic", q: "Why use convolutions instead of fully connected layers for images?", a: "Weight sharing and locality: one small filter is reused at every position, so the number of weights doesn't grow with image size, and a feature learned in one place is detected everywhere (translation equivariance)." },
    { level: "basic", q: "What is the output size of a convolution?", a: "⌊(n + 2p − k)/s⌋ + 1 for input size n, padding p, kernel k, stride s. E.g. 32×32 with a 3×3 kernel, padding 1, stride 1 stays 32×32." },
    { level: "intermediate", q: "What does pooling do?", a: "It downsamples (max or average over small windows), which grows the receptive field, cuts compute, and adds a little invariance to small shifts. Many modern nets use strided convolutions instead." },
    { level: "intermediate", q: "How many parameters does a conv layer have?", a: "k × k × C_in × C_out weights plus C_out biases. A 3×3 conv from 64 to 128 channels has 73,728 weights, regardless of image size." },
    { level: "advanced", q: "What is the receptive field and why does depth matter?", a: "The input region that affects one output unit. Each 3×3 layer adds 2 pixels (more after strides/pooling), so deep stacks see large regions while keeping filters small and adding non-linearities between them." },
  ],
});

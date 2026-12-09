import type { RoadmapEntry } from "@/lib/content/types";

/**
 * Every algorithm planned for v1. Slugs here are the canonical module folder
 * names (web/content/algorithms/<slug>/). Implemented modules come from
 * registry.generated.ts; anything only listed here shows as "planned".
 *
 * Keep one entry per line: scripts/new-algorithm.mjs parses this file.
 */
export const roadmap: RoadmapEntry[] = [
  // Classic ML
  { slug: "linear-regression", title: "Linear Regression", family: "classic-ml" },
  { slug: "logistic-regression", title: "Logistic Regression", family: "classic-ml" },
  { slug: "knn", title: "k-Nearest Neighbors", family: "classic-ml" },
  { slug: "naive-bayes", title: "Naive Bayes", family: "classic-ml" },
  { slug: "decision-tree", title: "Decision Tree", family: "classic-ml" },
  { slug: "random-forest", title: "Random Forest", family: "classic-ml" },
  { slug: "gradient-boosting", title: "Gradient Boosting", family: "classic-ml" },
  { slug: "svm", title: "Support Vector Machine", family: "classic-ml" },
  { slug: "k-means", title: "k-Means Clustering", family: "classic-ml" },
  { slug: "pca", title: "Principal Component Analysis", family: "classic-ml" },

  // Neural net fundamentals
  { slug: "perceptron", title: "Perceptron", family: "nn-fundamentals" },
  { slug: "mlp-backprop", title: "MLP & Backpropagation", family: "nn-fundamentals" },
  { slug: "activation-functions", title: "Activation Functions", family: "nn-fundamentals" },
  { slug: "loss-functions", title: "Loss Functions", family: "nn-fundamentals" },
  { slug: "optimizers", title: "Optimizers (SGD, Momentum, Adam)", family: "nn-fundamentals" },
  { slug: "regularization", title: "Regularization & Dropout", family: "nn-fundamentals" },
  { slug: "batch-norm", title: "Batch Normalization", family: "nn-fundamentals" },
  { slug: "weight-init", title: "Weight Initialization", family: "nn-fundamentals" },

  // Deep architectures
  { slug: "cnn", title: "Convolutional Neural Network", family: "deep-architectures" },
  { slug: "resnet", title: "Residual Networks", family: "deep-architectures" },
  { slug: "rnn", title: "Recurrent Neural Network", family: "deep-architectures" },
  { slug: "lstm-gru", title: "LSTM & GRU", family: "deep-architectures" },
  { slug: "embeddings", title: "Embeddings", family: "deep-architectures" },
  { slug: "attention", title: "Attention", family: "deep-architectures" },
  { slug: "transformer", title: "Transformer", family: "deep-architectures" },

  // Generative · RL · Search
  { slug: "autoencoder-vae", title: "Autoencoders & VAE", family: "generative-rl-search" },
  { slug: "gan", title: "Generative Adversarial Network", family: "generative-rl-search" },
  { slug: "diffusion", title: "Diffusion Models", family: "generative-rl-search" },
  { slug: "mdp-value-iteration", title: "MDPs & Value Iteration", family: "generative-rl-search" },
  { slug: "q-learning", title: "Q-Learning", family: "generative-rl-search" },
  { slug: "policy-gradient", title: "Policy Gradient", family: "generative-rl-search" },
  { slug: "a-star", title: "A* Search", family: "generative-rl-search" },
  { slug: "minimax-alpha-beta", title: "Minimax & Alpha-Beta", family: "generative-rl-search" },
  { slug: "mcts", title: "Monte Carlo Tree Search", family: "generative-rl-search" },

  // LLMs & Agents
  { slug: "tokenization", title: "Tokenization (BPE)", family: "llms-agents" },
  { slug: "llm-decoding", title: "LLM Decoding & Sampling", family: "llms-agents" },
  { slug: "llm-inference", title: "LLM Inference: KV Cache & Context", family: "llms-agents" },
  { slug: "llm-training-alignment", title: "Training & Alignment (SFT, RLHF, DPO, LoRA)", family: "llms-agents" },
  { slug: "prompting-structured-output", title: "Prompting & Structured Output", family: "llms-agents" },
  { slug: "tool-calling", title: "Tool Calling", family: "llms-agents" },
  { slug: "rag", title: "Retrieval-Augmented Generation", family: "llms-agents" },
  { slug: "react-agent-loop", title: "ReAct & the Agent Loop", family: "llms-agents" },
  { slug: "langchain-langgraph", title: "LangChain & LangGraph", family: "llms-agents" },
  { slug: "google-adk", title: "Google ADK", family: "llms-agents" },
  { slug: "agent-memory-mem0", title: "Agent Memory (mem0)", family: "llms-agents" },
  { slug: "agent-harness", title: "Building an Agent Harness", family: "llms-agents" },
  { slug: "multi-agent-orchestration", title: "Multi-Agent Orchestration", family: "llms-agents" },
  { slug: "agent-evals-guardrails", title: "Agent Evals & Guardrails", family: "llms-agents" },
];

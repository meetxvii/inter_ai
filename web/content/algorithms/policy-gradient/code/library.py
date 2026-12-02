"""PyTorch REINFORCE: a tiny policy network on a multi-armed bandit."""

import torch
from torch import nn

torch.manual_seed(0)
true_means = torch.tensor([0.1, 0.5, 0.9, 0.3])  # arm 2 is best
policy = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 4))
opt = torch.optim.Adam(policy.parameters(), lr=0.05)
baseline = 0.0

for step in range(300):
    dist = torch.distributions.Categorical(logits=policy(torch.ones(1, 1)).squeeze(0))
    arms = dist.sample((16,))
    rewards = torch.bernoulli(true_means[arms])
    loss = -(dist.log_prob(arms) * (rewards - baseline)).mean()  # REINFORCE with a baseline
    opt.zero_grad()
    loss.backward()
    opt.step()
    baseline = 0.9 * baseline + 0.1 * rewards.mean().item()

probs = torch.softmax(policy(torch.ones(1, 1)), -1).squeeze()
print("arm probabilities:", probs.detach().numpy().round(3))
assert probs.argmax().item() == 2

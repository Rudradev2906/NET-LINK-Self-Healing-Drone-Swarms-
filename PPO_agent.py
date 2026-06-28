# ======================= HEADLESS SAFE =======================
import matplotlib
matplotlib.use("Agg")
# =============================================================

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================
# Actor-Critic Network
# =============================================================

class ActorCritic(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(s_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )

        self.mu = nn.Linear(256, a_dim)
        self.log_std = nn.Parameter(torch.zeros(a_dim))
        self.value = nn.Linear(256, 1)

    def forward(self, s):
        x = self.shared(s)
        return self.mu(x), self.log_std.exp(), self.value(x)

    def act(self, s):
        mu, std, v = self(s)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(-1)
        return a, logp, v


# =============================================================
# Environment & Setup
# =============================================================

env = gym.make("Humanoid-v5")

s_dim = env.observation_space.shape[0]
a_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

model = ActorCritic(s_dim, a_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=3e-4)

# =============================================================
# Hyperparameters (TUNED)
# =============================================================

GAMMA = 0.99
LAMBDA = 0.95
CLIP = 0.1
VALUE_CLIP = 0.2
ENTROPY_COEF = 0.01     # 🔥 CRITICAL
EPOCHS = 10
BATCH_SIZE = 4096
EPISODES = 10000

# =============================================================
# Training
# =============================================================

rewards = []

for ep in range(EPISODES):
    states, actions, logps, values, rewards_ep, dones = [], [], [], [], [], []

    s, _ = env.reset()
    ep_r = 0

    while len(states) < BATCH_SIZE:
        s_t = torch.FloatTensor(s).unsqueeze(0).to(device)
        with torch.no_grad():
            a, logp, v = model.act(s_t)

        a_np = torch.tanh(a).cpu().numpy()[0] * max_action
        ns, r, d, t, _ = env.step(a_np)

        states.append(s)
        actions.append(a.cpu().numpy()[0])
        logps.append(logp.cpu().numpy())
        values.append(v.cpu().numpy()[0])
        rewards_ep.append(r)
        dones.append(d or t)

        s = ns
        ep_r += r
        if d or t:
            s, _ = env.reset()

    rewards.append(ep_r)

    # =========================================================
    # GAE Computation
    # =========================================================

    values.append(0)
    adv, gae = [], 0

    for i in reversed(range(len(rewards_ep))):
        delta = rewards_ep[i] + GAMMA * values[i+1] * (1 - dones[i]) - values[i]
        gae = delta + GAMMA * LAMBDA * (1 - dones[i]) * gae
        adv.insert(0, gae)

    adv = torch.from_numpy(np.array(adv)).float().to(device)  # Most efficient!
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)   # 🔥 normalize advantages

    returns = adv + torch.FloatTensor(values[:-1]).to(device)

    states = torch.FloatTensor(states).to(device)
    actions = torch.FloatTensor(actions).to(device)
    old_logps = torch.FloatTensor(logps).to(device)

    # =========================================================
    # PPO Update
    # =========================================================

    for _ in range(EPOCHS):
        mu, std, val = model(states)
        dist = torch.distributions.Normal(mu, std)

        new_logps = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1).mean()

        ratio = torch.exp(new_logps - old_logps)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv

        actor_loss = -torch.min(surr1, surr2).mean()

        value_pred_clipped = returns + (val.squeeze() - returns).clamp(
            -VALUE_CLIP, VALUE_CLIP
        )
        value_loss = torch.max(
            (returns - val.squeeze()).pow(2),
            (returns - value_pred_clipped).pow(2)
        ).mean()

        loss = actor_loss + 0.5 * value_loss - ENTROPY_COEF * entropy

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    print(f"PPO | Episode {ep:4d} | Reward {ep_r:8.1f}")

# =============================================================
# Save Outputs
# =============================================================

torch.save(model.state_dict(), "ppo_actorcritic_final.pth")

pd.DataFrame({
    "episode": np.arange(len(rewards)),
    "reward": rewards
}).to_csv("ppo_rewards.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(rewards, alpha=0.4)
plt.plot(np.convolve(rewards, np.ones(50)/50, mode="valid"), linewidth=2)
plt.title("PPO on Humanoid-v5")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid()
plt.savefig("ppo_rewards.png")

print("✅ PPO training complete (entropy + advantage norm + value clip).")

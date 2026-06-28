# ======================= HEADLESS SAFE =======================
import matplotlib
matplotlib.use("Agg")
# =============================================================

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import pandas as pd

from discrete_humanoid import DiscreteHumanoid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================
# Q Network
# =============================================================

class QNet(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, a_dim)
        )

    def forward(self, s):
        return self.net(s)


# =============================================================
# Replay Buffer
# =============================================================

class ReplayBuffer:
    def __init__(self, size=200_000):
        self.buffer = deque(maxlen=size)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.asarray(state),
            int(action),
            float(reward),
            np.asarray(next_state),
            float(done)
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)

        return (
            torch.from_numpy(np.array(s)).float().to(device),
            torch.from_numpy(np.array(a)).long().to(device),
            torch.from_numpy(np.array(r)).float().unsqueeze(1).to(device),
            torch.from_numpy(np.array(ns)).float().to(device),
            torch.from_numpy(np.array(d)).float().unsqueeze(1).to(device),
        )

    def __len__(self):
        return len(self.buffer)


# =============================================================
# Environment
# =============================================================

env = DiscreteHumanoid(gym.make("Humanoid-v5"))
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n

# =============================================================
# Networks
# =============================================================

q_net = QNet(s_dim, a_dim).to(device)
target_q = QNet(s_dim, a_dim).to(device)
target_q.load_state_dict(q_net.state_dict())

optimizer = optim.Adam(q_net.parameters(), lr=1e-4)
buffer = ReplayBuffer()

# =============================================================
# Hyperparameters
# =============================================================

GAMMA = 0.99
TAU = 0.005
BATCH_SIZE = 128
EPS = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.995
EPISODES = 10000

# =============================================================
# Training Loop
# =============================================================

rewards = []

for ep in range(EPISODES):
    s, _ = env.reset()
    ep_r = 0

    while True:
        if random.random() < EPS:
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                q = q_net(torch.FloatTensor(s).unsqueeze(0).to(device))
                a = q.argmax().item()

        ns, r, d, t, _ = env.step(a)
        done = d or t

        buffer.push(s, a, r, ns, float(done))
        s = ns
        ep_r += r

        if len(buffer) > BATCH_SIZE:
            batch_s, batch_a, batch_r, batch_ns, batch_d = buffer.sample(BATCH_SIZE)

            with torch.no_grad():
                q_target = target_q(batch_ns).max(1, keepdim=True)[0]
                y = batch_r + GAMMA * (1 - batch_d) * q_target

            q_val = q_net(batch_s).gather(1, batch_a.unsqueeze(1))
            loss = nn.MSELoss()(q_val, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            for p, tp in zip(q_net.parameters(), target_q.parameters()):
                tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

        if done:
            break

    EPS = max(EPS * EPS_DECAY, EPS_MIN)
    rewards.append(ep_r)
    print(f"DQN | Episode {ep:4d} | Reward: {ep_r:8.1f} | Epsilon: {EPS:.3f}")

# =============================================================
# Save Outputs
# =============================================================

torch.save(q_net.state_dict(), "dqn_humanoid_final.pth")

pd.DataFrame({
    "episode": np.arange(len(rewards)),
    "reward": rewards
}).to_csv("dqn_rewards.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(rewards, alpha=0.4, label="Episode Reward")
plt.plot(
    np.convolve(rewards, np.ones(50) / 50, mode="valid"),
    linewidth=2,
    label="Moving Average (50)"
)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("DQN on Discrete Humanoid-v5")
plt.legend()
plt.grid()
plt.savefig("dqn_rewards.png")

print("✅ DQN training complete. Model, CSV, and plot saved.")
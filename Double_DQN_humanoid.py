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

# =============================================================
# Device
# =============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================
# Q-Network
# =============================================================

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim)
        )

    def forward(self, state):
        return self.net(state)

# =============================================================
# Replay Buffer
# =============================================================

class ReplayBuffer:
    def __init__(self, capacity=200_000):
        self.buffer = deque(maxlen=capacity)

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
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

# =============================================================
# Networks
# =============================================================

q_net = QNetwork(state_dim, action_dim).to(device)
target_q_net = QNetwork(state_dim, action_dim).to(device)
target_q_net.load_state_dict(q_net.state_dict())

optimizer = optim.Adam(q_net.parameters(), lr=1e-4)
replay_buffer = ReplayBuffer()

# =============================================================
# Hyperparameters
# =============================================================

GAMMA = 0.99
TAU = 0.005
BATCH_SIZE = 128

EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

EPISODES = 10000

# =============================================================
# Training Loop
# =============================================================

episode_rewards = []

for ep in range(EPISODES):
    state, _ = env.reset()
    ep_reward = 0.0

    while True:
        # ---- Epsilon-greedy action selection ----
        if random.random() < EPSILON:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = q_net(
                    torch.FloatTensor(state).unsqueeze(0).to(device)
                )
                action = q_values.argmax(dim=1).item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        replay_buffer.push(state, action, reward, next_state, float(done))

        state = next_state
        ep_reward += reward

        # ---- Training step ----
        if len(replay_buffer) > BATCH_SIZE:
            batch_s, batch_a, batch_r, batch_ns, batch_d = replay_buffer.sample(BATCH_SIZE)

            # -------- Double DQN target --------
            with torch.no_grad():
                next_actions = q_net(batch_ns).argmax(dim=1, keepdim=True)
                target_q = target_q_net(batch_ns).gather(1, next_actions)
                y = batch_r + GAMMA * (1 - batch_d) * target_q

            q_pred = q_net(batch_s).gather(1, batch_a.unsqueeze(1))
            loss = nn.MSELoss()(q_pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # ---- Soft update target network ----
            for p, tp in zip(q_net.parameters(), target_q_net.parameters()):
                tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

        if done:
            break

    EPSILON = max(EPSILON * EPSILON_DECAY, EPSILON_MIN)
    episode_rewards.append(ep_reward)

    print(
        f"Double DQN | Episode {ep:4d} | "
        f"Reward: {ep_reward:8.1f} | "
        f"Epsilon: {EPSILON:.3f}"
    )

# =============================================================
# Save Outputs
# =============================================================

torch.save(q_net.state_dict(), "double_dqn_humanoid_final.pth")

pd.DataFrame({
    "episode": np.arange(len(episode_rewards)),
    "reward": episode_rewards
}).to_csv("double_dqn_rewards.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(episode_rewards, alpha=0.4, label="Episode Reward")
plt.plot(
    np.convolve(episode_rewards, np.ones(50) / 50, mode="valid"),
    linewidth=2,
    label="Moving Average (50)"
)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Double DQN on Discrete Humanoid-v5")
plt.legend()
plt.grid()
plt.savefig("double_dqn_rewards.png")

print("✅ Double DQN training complete. Model, CSV, and plot saved.")
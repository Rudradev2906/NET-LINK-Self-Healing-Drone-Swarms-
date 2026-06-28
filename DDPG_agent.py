# ======================= HEADLESS SAFE =======================
import matplotlib
matplotlib.use("Agg")   # IMPORTANT for remote GPU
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

# =============================================================
# Actor and Critic Networks
# =============================================================

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.max_action = max_action
        self.net = nn.Sequential(
            nn.Linear(state_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 300),
            nn.ReLU(),
            nn.Linear(300, action_dim),
            nn.Tanh()
        )

    def forward(self, state):
        return self.max_action * self.net(state)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 300),
            nn.ReLU(),
            nn.Linear(300, 1)
        )

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=1))

# =============================================================
# Replay Buffer
# =============================================================

class ReplayBuffer:
    def __init__(self, capacity=1_000_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.FloatTensor(s),
            torch.FloatTensor(a),
            torch.FloatTensor(r).unsqueeze(1),
            torch.FloatTensor(ns),
            torch.FloatTensor(d).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)

# =============================================================
# Ornstein–Uhlenbeck Noise
# =============================================================

class OUNoise:
    def __init__(self, action_dim, mu=0., theta=0.15, sigma=0.2):
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(action_dim) * mu

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(len(self.state))
        self.state += dx
        return self.state

# =============================================================
# Training Setup
# =============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = gym.make("Humanoid-v5")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

actor = Actor(state_dim, action_dim, max_action).to(device)
critic = Critic(state_dim, action_dim).to(device)
target_actor = Actor(state_dim, action_dim, max_action).to(device)
target_critic = Critic(state_dim, action_dim).to(device)

target_actor.load_state_dict(actor.state_dict())
target_critic.load_state_dict(critic.state_dict())

actor_opt = optim.Adam(actor.parameters(), lr=1e-4)
critic_opt = optim.Adam(critic.parameters(), lr=1e-3)

replay_buffer = ReplayBuffer()
noise = OUNoise(action_dim)

# Hyperparameters
GAMMA = 0.99
TAU = 0.005
BATCH_SIZE = 256
EPISODES = 10000
SAVE_EVERY = 5000

# =============================================================
# Logging
# =============================================================

episode_rewards = []
actor_losses = []
critic_losses = []

# =============================================================
# Training Loop
# =============================================================

for ep in range(EPISODES):
    state, _ = env.reset()
    noise.state = np.ones(action_dim) * noise.mu
    ep_reward = 0

    while True:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

        action = actor(state_tensor).detach().cpu().numpy()[0]
        action = np.clip(action + noise.sample(), -max_action, max_action)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        replay_buffer.push(state, action, reward, next_state, float(done))
        state = next_state
        ep_reward += reward

        if len(replay_buffer) > BATCH_SIZE:
            s, a, r, ns, d = replay_buffer.sample(BATCH_SIZE)
            s, a, r, ns, d = s.to(device), a.to(device), r.to(device), ns.to(device), d.to(device)

            # ----- Critic Update -----
            with torch.no_grad():
                target_q = target_critic(ns, target_actor(ns))
                y = r + GAMMA * (1 - d) * target_q

            q_val = critic(s, a)
            critic_loss = nn.MSELoss()(q_val, y)
            critic_losses.append(critic_loss.item())

            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()

            # ----- Actor Update -----
            actor_loss = -critic(s, actor(s)).mean()
            actor_losses.append(actor_loss.item())

            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()

            # ----- Soft Update -----
            for p, tp in zip(actor.parameters(), target_actor.parameters()):
                tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)
            for p, tp in zip(critic.parameters(), target_critic.parameters()):
                tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

        if done:
            break

    episode_rewards.append(ep_reward)
    print(f"Episode {ep} | Reward: {ep_reward:.1f}")

    # ----- Checkpoint -----
    if (ep + 1) % SAVE_EVERY == 0:
        torch.save({
            "episode": ep,
            "actor_state": actor.state_dict(),
            "critic_state": critic.state_dict(),
        }, f"checkpoint_ep{ep+1}.pth")
        print(f"🔖 Saved checkpoint at episode {ep+1}")

# =============================================================
# Save Final Demo Model
# =============================================================

torch.save(actor.state_dict(), "ddpg_actor_final.pth")
print("✅ Final actor saved for demo")

# =============================================================
# Plotting
# =============================================================

def moving_average(x, window=50):
    return np.convolve(x, np.ones(window)/window, mode="valid")

# Reward Curve
plt.figure(figsize=(8, 5))
plt.plot(episode_rewards, alpha=0.4, label="Reward")
plt.plot(moving_average(episode_rewards), linewidth=2, label="Smoothed (50)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("DDPG on Humanoid-v5")
plt.legend()
plt.grid()
plt.savefig("reward_curve.png")

# Critic Loss
plt.figure(figsize=(8, 5))
plt.plot(critic_losses)
plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Critic Loss")
plt.grid()
plt.savefig("critic_loss.png")

# Actor Loss
plt.figure(figsize=(8, 5))
plt.plot(actor_losses)
plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Actor Loss")
plt.grid()
plt.savefig("actor_loss.png")

# Save CSV
pd.DataFrame({
    "episode": np.arange(len(episode_rewards)),
    "reward": episode_rewards
}).to_csv("rewards.csv", index=False)

print("📊 Plots & CSV saved")

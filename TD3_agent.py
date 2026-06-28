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

# =============================================================
# Actor and Twin Critics
# =============================================================

class Actor(nn.Module):
    def __init__(self, s_dim, a_dim, max_a):
        super().__init__()
        self.max_a = max_a
        self.net = nn.Sequential(
            nn.Linear(s_dim, 400), nn.ReLU(),
            nn.Linear(400, 300), nn.ReLU(),
            nn.Linear(300, a_dim), nn.Tanh()
        )

    def forward(self, s):
        return self.max_a * self.net(s)


class Critic(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim + a_dim, 400), nn.ReLU(),
            nn.Linear(400, 300), nn.ReLU(),
            nn.Linear(300, 1)
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=1))


# =============================================================
# Replay Buffer
# =============================================================

class ReplayBuffer:
    def __init__(self, capacity=1_000_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *transition):
        self.buffer.append(transition)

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
# Training Setup
# =============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = gym.make("Humanoid-v5")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

actor = Actor(state_dim, action_dim, max_action).to(device)
critic1 = Critic(state_dim, action_dim).to(device)
critic2 = Critic(state_dim, action_dim).to(device)

target_actor = Actor(state_dim, action_dim, max_action).to(device)
target_critic1 = Critic(state_dim, action_dim).to(device)
target_critic2 = Critic(state_dim, action_dim).to(device)

target_actor.load_state_dict(actor.state_dict())
target_critic1.load_state_dict(critic1.state_dict())
target_critic2.load_state_dict(critic2.state_dict())

actor_opt = optim.Adam(actor.parameters(), lr=1e-4)
critic1_opt = optim.Adam(critic1.parameters(), lr=1e-3)
critic2_opt = optim.Adam(critic2.parameters(), lr=1e-3)

buffer = ReplayBuffer()

# Hyperparameters
GAMMA = 0.99
TAU = 0.005
BATCH_SIZE = 256
POLICY_DELAY = 2
NOISE_STD = 0.2
NOISE_CLIP = 0.5
EPISODES = 10000

# =============================================================
# Logging
# =============================================================

episode_rewards = []
actor_losses = []
critic_losses = []

# =============================================================
# Training Loop
# =============================================================

step = 0
for ep in range(EPISODES):
    state, _ = env.reset()
    ep_reward = 0

    while True:
        step += 1
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)

        action = actor(state_t).detach().cpu().numpy()[0]
        noise_scale = max(0.02, 0.1 * (1 - ep / EPISODES))
        action += np.random.normal(0, noise_scale, size=action_dim)

        action = np.clip(action, -max_action, max_action)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        buffer.push(state, action, reward, next_state, float(done))
        state = next_state
        ep_reward += reward

        if len(buffer) > BATCH_SIZE:
            s, a, r, ns, d = buffer.sample(BATCH_SIZE)
            s, a, r, ns, d = s.to(device), a.to(device), r.to(device), ns.to(device), d.to(device)

            with torch.no_grad():
                noise = (torch.randn_like(a) * NOISE_STD).clamp(-NOISE_CLIP, NOISE_CLIP)
                next_action = (target_actor(ns) + noise).clamp(-max_action, max_action)
                target_q = torch.min(
                    target_critic1(ns, next_action),
                    target_critic2(ns, next_action)
                )
                y = r + GAMMA * (1 - d) * target_q

            q1 = critic1(s, a)
            q2 = critic2(s, a)
            loss_c1 = nn.MSELoss()(q1, y)
            loss_c2 = nn.MSELoss()(q2, y)

            critic1_opt.zero_grad()
            loss_c1.backward()
            critic1_opt.step()

            critic2_opt.zero_grad()
            loss_c2.backward()
            critic2_opt.step()

            critic_losses.append((loss_c1.item() + loss_c2.item()) / 2)

            if step % POLICY_DELAY == 0:
                actor_loss = -critic1(s, actor(s)).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()
                actor_losses.append(actor_loss.item())

                for p, tp in zip(actor.parameters(), target_actor.parameters()):
                    tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)
                for p, tp in zip(critic1.parameters(), target_critic1.parameters()):
                    tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)
                for p, tp in zip(critic2.parameters(), target_critic2.parameters()):
                    tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

        if done:
            break

    episode_rewards.append(ep_reward)
    print(f"TD3 | Episode {ep} | Reward: {ep_reward:.1f}")

# =============================================================
# Save Model & Plots
# =============================================================

torch.save(actor.state_dict(), "td3_actor_final.pth")

pd.DataFrame({
    "episode": np.arange(len(episode_rewards)),
    "reward": episode_rewards
}).to_csv("td3_rewards.csv", index=False)

plt.figure()
plt.plot(episode_rewards, alpha=0.4)
plt.plot(np.convolve(episode_rewards, np.ones(50)/50, mode="valid"))
plt.title("TD3 Reward Curve")
plt.savefig("td3_rewards.png")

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
# Device
# =============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================
# Actor & Critics
# =============================================================

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.max_action = max_action

        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )

        self.mu = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)

    def sample(self, state):
        x = self.net(state)
        mu = self.mu(x)
        log_std = self.log_std(x).clamp(-20, 2)
        std = log_std.exp()

        eps = torch.randn_like(std)
        action = mu + eps * std

        log_prob = -0.5 * (
            eps.pow(2) + 2 * log_std + np.log(2 * np.pi)
        )
        log_prob = log_prob.sum(dim=1, keepdim=True)

        action = torch.tanh(action)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=1, keepdim=True)

        return self.max_action * action, log_prob

    def deterministic(self, state):
        x = self.net(state)
        mu = self.mu(x)
        action = torch.tanh(mu)
        return self.max_action * action


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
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
            torch.FloatTensor(s).to(device),
            torch.FloatTensor(a).to(device),
            torch.FloatTensor(r).unsqueeze(1).to(device),
            torch.FloatTensor(ns).to(device),
            torch.FloatTensor(d).unsqueeze(1).to(device),
        )

    def __len__(self):
        return len(self.buffer)


# =============================================================
# Environment & Setup
# =============================================================

env = gym.make("Humanoid-v5")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

actor = Actor(state_dim, action_dim, max_action).to(device)

critic1 = Critic(state_dim, action_dim).to(device)
critic2 = Critic(state_dim, action_dim).to(device)

target_critic1 = Critic(state_dim, action_dim).to(device)
target_critic2 = Critic(state_dim, action_dim).to(device)

target_critic1.load_state_dict(critic1.state_dict())
target_critic2.load_state_dict(critic2.state_dict())

actor_opt = optim.Adam(actor.parameters(), lr=3e-4)
critic1_opt = optim.Adam(critic1.parameters(), lr=3e-4)
critic2_opt = optim.Adam(critic2.parameters(), lr=3e-4)

# ---- Learned entropy temperature ----
log_alpha = torch.zeros(1, requires_grad=True, device=device)
alpha_opt = optim.Adam([log_alpha], lr=3e-4)
target_entropy = -action_dim

replay_buffer = ReplayBuffer()

# =============================================================
# Hyperparameters
# =============================================================

GAMMA = 0.99
TAU = 0.005
BATCH_SIZE = 256
EPISODES = 10000

# =============================================================
# Training Loop
# =============================================================

episode_rewards = []
total_steps = 0

for ep in range(EPISODES):
    state, _ = env.reset()
    ep_reward = 0.0

    while True:
        total_steps += 1
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)

        with torch.no_grad():
            action, _ = actor.sample(state_t)
        action_np = action.cpu().numpy()[0]

        next_state, reward, terminated, truncated, _ = env.step(action_np)
        done = terminated or truncated

        replay_buffer.push(state, action_np, reward, next_state, float(done))
        state = next_state
        ep_reward += reward

        if len(replay_buffer) > BATCH_SIZE:
            s, a, r, ns, d = replay_buffer.sample(BATCH_SIZE)

            # ---- Critic target ----
            with torch.no_grad():
                next_action, next_logp = actor.sample(ns)
                alpha = log_alpha.exp()
                target_q = torch.min(
                    target_critic1(ns, next_action),
                    target_critic2(ns, next_action)
                ) - alpha * next_logp

                y = r + GAMMA * (1 - d) * target_q

            # ---- Critic updates ----
            critic1_loss = nn.MSELoss()(critic1(s, a), y)
            critic2_loss = nn.MSELoss()(critic2(s, a), y)

            critic1_opt.zero_grad()
            critic1_loss.backward()
            critic1_opt.step()

            critic2_opt.zero_grad()
            critic2_loss.backward()
            critic2_opt.step()

            # ---- Actor update ----
            new_action, logp = actor.sample(s)
            q_val = torch.min(
                critic1(s, new_action),
                critic2(s, new_action)
            )

            actor_loss = (log_alpha.exp() * logp - q_val).mean()

            actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

            # ---- Alpha update ----
            alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()

            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            # ---- Target critics update ----
            for p, tp in zip(critic1.parameters(), target_critic1.parameters()):
                tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

            for p, tp in zip(critic2.parameters(), target_critic2.parameters()):
                tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

        if done:
            break

    episode_rewards.append(ep_reward)
    print(
        f"SAC | Ep {ep:4d} | Reward {ep_reward:8.1f} | α {log_alpha.exp().item():.3f}"
    )

# =============================================================
# Save Outputs
# =============================================================

torch.save(actor.state_dict(), "sac_actor_final.pth")

pd.DataFrame({
    "episode": np.arange(len(episode_rewards)),
    "reward": episode_rewards
}).to_csv("sac_rewards.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(episode_rewards, alpha=0.4)
plt.plot(np.convolve(episode_rewards, np.ones(50)/50, mode="valid"), linewidth=2)
plt.title("SAC on Humanoid-v5")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid()
plt.savefig("sac_rewards.png")

print("✅ SAC training complete (learned α).")

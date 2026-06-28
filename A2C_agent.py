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

# =============================================================
# Device
# =============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =============================================================
# Actor–Critic Network
# =============================================================

class ActorCritic(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(s_dim, 256), 
            nn.Tanh(),
            nn.Linear(256, 256), 
            nn.Tanh()
        )
        self.mu = nn.Linear(256, a_dim)
        self.log_std = nn.Parameter(torch.zeros(a_dim))
        self.v = nn.Linear(256, 1)
        
        # 🔥 Xavier initialization for stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, s):
        x = self.fc(s)
        mu = self.mu(x)
        log_std = self.log_std.clamp(-20, 2)
        std = log_std.exp()
        v = self.v(x)
        return mu, std, v

    def act(self, s):
        mu, std, v = self(s)
        
        # 🔥🔥 CRITICAL: Check for NaN/Inf BEFORE distribution
        if not torch.isfinite(mu).all():
            print(f"⚠️  NaN in mu: {mu}")
            return None, None, None, None
        if not torch.isfinite(std).all():
            print(f"⚠️  NaN in std: {std}")
            return None, None, None, None
        if not torch.isfinite(v).all():
            print(f"⚠️  NaN in value: {v}")
            return None, None, None, None
        
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(-1)
        entropy = dist.entropy().sum(-1)
        return a, logp, entropy, v


# =============================================================
# Environment
# =============================================================

env = gym.make("Humanoid-v5")
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

print(f"State dim: {s_dim}, Action dim: {a_dim}")

# =============================================================
# Optimizer & Hyperparameters
# =============================================================

model = ActorCritic(s_dim, a_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=3e-4)

GAMMA = 0.99
ENTROPY_COEF = 0.01
N_STEPS = 5
EPISODES = 10000
VALUE_LOSS_COEF = 0.5
MAX_GRAD_NORM = 0.5

print(f"Hyperparameters: LR=3e-4, GAMMA={GAMMA}, ENTROPY={ENTROPY_COEF}, N_STEPS={N_STEPS}")

# =============================================================
# Training
# =============================================================

rewards = []
nan_count = 0

for ep in range(EPISODES):
    s, _ = env.reset()
    ep_reward = 0
    episode_broken = False

    states, logps, entropies, values, rewards_n, dones = [], [], [], [], [], []

    while True:
        s_t = torch.FloatTensor(s).unsqueeze(0).to(device)
        
        # 🔥 Check input state for NaN
        if not torch.isfinite(s_t).all():
            print(f"⚠️  NaN in state at episode {ep}, breaking")
            episode_broken = True
            break
        
        a, logp, entropy, v = model.act(s_t)
        
        # 🔥🔥 CRITICAL: Handle NaN from network
        if a is None:
            nan_count += 1
            print(f"⚠️  NaN detected in episode {ep}, count: {nan_count}")
            episode_broken = True
            break

        a = torch.tanh(a)
        a_np = a.detach().cpu().numpy()[0] * max_action

        ns, r, d, t, _ = env.step(a_np)

        states.append(s)
        logps.append(logp)
        entropies.append(entropy)
        values.append(v.squeeze())
        rewards_n.append(r)
        dones.append(d or t)

        ep_reward += r
        s = ns

        # -------- N-step update --------
        if len(rewards_n) == N_STEPS or d or t:
            with torch.no_grad():
                if d or t:
                    next_value = 0.0
                else:
                    ns_t = torch.FloatTensor(ns).unsqueeze(0).to(device)
                    _, _, nv = model(ns_t)
                    next_value = nv.item()

            # Compute n-step return
            R = next_value
            returns = []
            for r_i, done_i in zip(reversed(rewards_n), reversed(dones)):
                R = r_i + GAMMA * R * (1 - done_i)
                returns.insert(0, R)

            returns = torch.FloatTensor(returns).to(device)
            returns = torch.clamp(returns, -1000.0, 1000.0)
            values_t = torch.stack(values)
            adv = returns - values_t

            # 🔥🔥 FIXED: advantage normalization with unbiased=False
            if adv.numel() > 1:
                adv_mean = adv.mean()
                adv_std = adv.std(unbiased=False)
                adv = (adv - adv_mean) / (adv_std + 1e-8)
            else:
                adv = adv * 0.0

            # 🔥 Check for NaN in advantages
            if not torch.isfinite(adv).all():
                print(f"⚠️  NaN in advantages, skipping update")
                states, logps, entropies, values, rewards_n, dones = [], [], [], [], [], []
                continue

            actor_loss = -(torch.stack(logps) * adv.detach()).mean()
            critic_loss = adv.pow(2).mean()
            entropy_loss = -torch.stack(entropies).mean()

            loss = actor_loss + VALUE_LOSS_COEF * critic_loss + ENTROPY_COEF * entropy_loss

            # 🔥 Skip update if loss is not finite
            if not torch.isfinite(loss):
                print(f"⚠️  Non-finite loss: {loss.item()}, skipping update")
                states, logps, entropies, values, rewards_n, dones = [], [], [], [], [], []
                continue

            optimizer.zero_grad()
            loss.backward()
            
            # 🔥 Check and clip gradients
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            if not torch.isfinite(grad_norm):
                print(f"⚠️  Non-finite gradient norm, skipping update")
                optimizer.zero_grad()
                states, logps, entropies, values, rewards_n, dones = [], [], [], [], [], []
                continue

            optimizer.step()

            states, logps, entropies, values, rewards_n, dones = [], [], [], [], [], []

        if d or t or episode_broken:
            break

    if not episode_broken:
        rewards.append(ep_reward)
    
    # Print progress
    if ep % 10 == 0 or ep < 10:
        if len(rewards) > 0:
            avg_reward = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
            print(f"A2C | Episode {ep:4d} | Reward {ep_reward:8.1f} | Avg-10 {avg_reward:8.1f} | NaN count: {nan_count}")
        else:
            print(f"A2C | Episode {ep:4d} | Episode broken | NaN count: {nan_count}")

# =============================================================
# Save Outputs
# =============================================================

if len(rewards) > 0:
    torch.save(model.state_dict(), "a2c_actorcritic_final.pth")

    pd.DataFrame({
        "episode": np.arange(len(rewards)),
        "reward": rewards
    }).to_csv("a2c_rewards.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(rewards, alpha=0.4, label="Episode Reward")
    if len(rewards) >= 50:
        smoothed = np.convolve(rewards, np.ones(50)/50, mode="valid")
        plt.plot(range(len(smoothed)), smoothed, linewidth=2, label="50-Episode Average")
    plt.title("A2C on Humanoid-v5")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("a2c_rewards.png", dpi=150, bbox_inches='tight')

    print(f"✅ A2C training complete! Total episodes: {len(rewards)}, NaN incidents: {nan_count}")
else:
    print(f"❌ Training failed - no successful episodes. NaN count: {nan_count}")
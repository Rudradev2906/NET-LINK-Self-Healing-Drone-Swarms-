import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from environment import NetLinkEnv
from collections import deque
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
import random

"""
MADDPG - FIXED VERSION with Critical Bug Fixes:
1. Fixed reward normalization causing training instability
2. Better network initialization
3. Proper exploration strategy
4. More appropriate hyperparameters
5. Fixed action selection during training
"""

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Revised Hyperparameters
BUFFER_SIZE = 50000
BATCH_SIZE = 64
GAMMA = 0.95  # Slightly lower for shorter horizon tasks
TAU = 0.01  # Faster soft update for dynamic environment
LR_ACTOR = 0.0003
LR_CRITIC = 0.001
MAX_EPISODES = 5000  # Reduced from 10000
MAX_STEPS = 300  # Reduced from 500 for faster episodes
WARMUP_STEPS = 2000  # Reduced warmup

class OUNoise:
    """Ornstein-Uhlenbeck process"""
    def __init__(self, size, mu=0., theta=0.15, sigma=0.3):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.state = self.mu.copy()

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state

class Actor(nn.Module):
    """Simplified actor network"""
    def __init__(self, state_dim, action_dim, n_agents, hidden_dim=128):
        super(Actor, self).__init__()
        
        self.n_agents = n_agents
        
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        
        # Better initialization
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, state):
        return self.net(state)

class Critic(nn.Module):
    """Centralized critic with all agents' info"""
    def __init__(self, state_dim, action_dim, n_agents, hidden_dim=128):
        super(Critic, self).__init__()
        
        total_state_dim = state_dim * n_agents
        total_action_dim = action_dim * n_agents
        
        self.net = nn.Sequential(
            nn.Linear(total_state_dim + total_action_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, states, actions):
        x = torch.cat([states, actions], dim=1)
        return self.net(x)

class ReplayBuffer:
    """Simple replay buffer"""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, *args):
        self.buffer.append(args)
    
    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
            
        samples = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*samples)
        
        states = torch.FloatTensor(np.array(states)).to(device)
        actions = torch.FloatTensor(np.array(actions)).to(device)
        rewards = torch.FloatTensor(np.array(rewards)).to(device)
        next_states = torch.FloatTensor(np.array(next_states)).to(device)
        dones = torch.FloatTensor(np.array(dones)).to(device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)

class MADDPGAgent:
    """Fixed MADDPG implementation"""
    def __init__(self, n_agents, state_dim, action_dim):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Create networks
        self.actors = [Actor(state_dim, action_dim, n_agents).to(device) for _ in range(n_agents)]
        self.critics = [Critic(state_dim, action_dim, n_agents).to(device) for _ in range(n_agents)]
        
        self.target_actors = [Actor(state_dim, action_dim, n_agents).to(device) for _ in range(n_agents)]
        self.target_critics = [Critic(state_dim, action_dim, n_agents).to(device) for _ in range(n_agents)]
        
        for i in range(n_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())
        
        # Optimizers
        self.actor_optimizers = [optim.Adam(actor.parameters(), lr=LR_ACTOR) 
                                for actor in self.actors]
        self.critic_optimizers = [optim.Adam(critic.parameters(), lr=LR_CRITIC) 
                                 for critic in self.critics]
        
        self.replay_buffer = ReplayBuffer(BUFFER_SIZE)
        
        # OU Noise for each agent
        self.noise_processes = [OUNoise(action_dim) for _ in range(n_agents)]
        
    def select_actions(self, states, add_noise=True, noise_scale=0.3):
        actions = []
        
        for i in range(self.n_agents):
            state = torch.FloatTensor(states[i]).unsqueeze(0).to(device)
            
            with torch.no_grad():
                action = self.actors[i](state).cpu().numpy()[0]
            
            if add_noise:
                noise = self.noise_processes[i].sample() * noise_scale
                action = np.clip(action + noise, -1, 1)
            
            actions.append(action)
        
        return np.array(actions)
    
    def update(self, batch_size):
        sample = self.replay_buffer.sample(batch_size)
        if sample is None:
            return None
            
        states, actions, rewards, next_states, dones = sample
        
        batch_size_actual = states.shape[0]
        states_flat = states.view(batch_size_actual, -1)
        actions_flat = actions.view(batch_size_actual, -1)
        next_states_flat = next_states.view(batch_size_actual, -1)
        
        total_critic_loss = 0
        total_actor_loss = 0
        
        for agent_idx in range(self.n_agents):
            # Update Critic
            with torch.no_grad():
                next_actions = []
                for i in range(self.n_agents):
                    next_action = self.target_actors[i](next_states[:, i, :])
                    next_actions.append(next_action)
                next_actions = torch.stack(next_actions, dim=1).view(batch_size_actual, -1)
                
                target_q = self.target_critics[agent_idx](next_states_flat, next_actions)
                target_q = rewards[:, agent_idx].unsqueeze(1) + GAMMA * target_q * (1 - dones[:, agent_idx].unsqueeze(1))
            
            current_q = self.critics[agent_idx](states_flat, actions_flat)
            critic_loss = F.mse_loss(current_q, target_q)
            
            self.critic_optimizers[agent_idx].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[agent_idx].parameters(), 0.5)
            self.critic_optimizers[agent_idx].step()
            
            total_critic_loss += critic_loss.item()
            
            # Update Actor
            current_actions = []
            for i in range(self.n_agents):
                if i == agent_idx:
                    action = self.actors[i](states[:, i, :])
                else:
                    action = self.actors[i](states[:, i, :]).detach()
                current_actions.append(action)
            current_actions = torch.stack(current_actions, dim=1).view(batch_size_actual, -1)
            
            actor_loss = -self.critics[agent_idx](states_flat, current_actions).mean()
            
            self.actor_optimizers[agent_idx].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[agent_idx].parameters(), 0.5)
            self.actor_optimizers[agent_idx].step()
            
            total_actor_loss += actor_loss.item()
        
        # Soft update
        self._soft_update()
        
        return total_critic_loss / self.n_agents, total_actor_loss / self.n_agents
    
    def _soft_update(self):
        for i in range(self.n_agents):
            for target_param, param in zip(self.target_actors[i].parameters(), self.actors[i].parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)
            
            for target_param, param in zip(self.target_critics[i].parameters(), self.critics[i].parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)
    
    def reset_noise(self):
        for noise in self.noise_processes:
            noise.reset()

def train_maddpg(difficulty="easy", run_name=None):
    if run_name is None:
        run_name = f"maddpg_fixed_{difficulty}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    run_dir = f"runs/{run_name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(f"{run_dir}/checkpoints", exist_ok=True)
    
    env = NetLinkEnv(difficulty=difficulty)
    agent = MADDPGAgent(n_agents=env.NUM_DRONES, state_dim=11, action_dim=2)
    
    episode_rewards = []
    success_rates = []
    chain_steps_history = []
    actor_losses = []
    critic_losses = []
    
    print("=" * 100)
    print(f"MADDPG FIXED - PROJECT NET-LINK")
    print(f"Run: {run_name} | Device: {device} | Difficulty: {difficulty.upper()}")
    print(f"Episodes: {MAX_EPISODES} | Max Steps: {MAX_STEPS} | Warmup: {WARMUP_STEPS}")
    print("=" * 100)
    
    total_steps = 0
    best_success_rate = 0
    
    for episode in range(MAX_EPISODES):
        states, _ = env.reset()
        episode_reward = 0
        chain_connected_steps = 0
        agent.reset_noise()
        
        # Decaying exploration
        noise_scale = max(0.05, 0.5 - (episode / MAX_EPISODES) * 0.45)
        
        for step in range(MAX_STEPS):
            # Warmup with random actions
            if total_steps < WARMUP_STEPS:
                actions = np.random.uniform(-1, 1, (env.NUM_DRONES, 2))
            else:
                actions = agent.select_actions(states, add_noise=True, noise_scale=noise_scale)
            
            next_states, reward, terminated, truncated, info = env.step(actions)
            
            # Store experiences (use raw reward, not normalized)
            rewards = np.full(env.NUM_DRONES, reward)
            dones = np.full(env.NUM_DRONES, float(terminated))
            
            agent.replay_buffer.push(states, actions, rewards, next_states, dones)
            
            # Update after warmup
            if total_steps >= WARMUP_STEPS and total_steps % 4 == 0:  # Update every 4 steps
                losses = agent.update(BATCH_SIZE)
                if losses:
                    critic_losses.append(losses[0])
                    actor_losses.append(losses[1])
            
            states = next_states
            episode_reward += reward
            total_steps += 1
            
            if info['chain_connected']:
                chain_connected_steps += 1
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        success = chain_connected_steps > MAX_STEPS * 0.4  # 40% threshold
        success_rates.append(1 if success else 0)
        chain_steps_history.append(chain_connected_steps)
        
        # Calculate metrics
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_success = np.mean(success_rates[-100:])
            avg_chain = np.mean(chain_steps_history[-100:])
            
            status = "✓" if success else "✗"
            print(f"Ep {episode+1:5d} {status} | "
                  f"R: {episode_reward:7.1f} | "
                  f"R_avg: {avg_reward:7.1f} | "
                  f"Success: {avg_success*100:5.1f}% | "
                  f"Chain: {chain_connected_steps:3d}/{step+1:3d} | "
                  f"Steps: {total_steps:6d}")
            
            # Save best model
            if avg_success > best_success_rate:
                best_success_rate = avg_success
                checkpoint = {
                    'actors': [actor.state_dict() for actor in agent.actors],
                    'critics': [critic.state_dict() for critic in agent.critics],
                    'episode': episode,
                    'success_rate': avg_success
                }
                torch.save(checkpoint, f'{run_dir}/checkpoints/best_model.pth')
        
        # Plot progress
        if (episode + 1) % 200 == 0:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Rewards
            axes[0, 0].plot(episode_rewards, alpha=0.3, label='Raw')
            if len(episode_rewards) >= 50:
                smooth = np.convolve(episode_rewards, np.ones(50)/50, mode='valid')
                axes[0, 0].plot(range(49, len(episode_rewards)), smooth, linewidth=2, label='Smoothed')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].set_title('Training Rewards')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Success rate
            if len(success_rates) >= 100:
                success_smooth = np.convolve(success_rates, np.ones(100)/100, mode='valid')
                axes[0, 1].plot(success_smooth, linewidth=2, color='green')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Success Rate')
            axes[0, 1].set_title('Success Rate (100-ep moving avg)')
            axes[0, 1].set_ylim([0, 1])
            axes[0, 1].grid(True, alpha=0.3)
            
            # Chain connectivity
            axes[1, 0].plot(chain_steps_history, alpha=0.3, label='Raw')
            if len(chain_steps_history) >= 50:
                smooth = np.convolve(chain_steps_history, np.ones(50)/50, mode='valid')
                axes[1, 0].plot(range(49, len(chain_steps_history)), smooth, linewidth=2, label='Smoothed')
            axes[1, 0].axhline(y=MAX_STEPS*0.4, color='r', linestyle='--', label='Success Threshold')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Chain Connected Steps')
            axes[1, 0].set_title('Chain Connectivity Duration')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Statistics
            recent_rewards = episode_rewards[-100:]
            recent_success = success_rates[-100:]
            recent_chain = chain_steps_history[-100:]
            
            stats_text = f"""
Recent Performance (last 100 episodes):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Avg Reward:        {np.mean(recent_rewards):>10.1f}
Success Rate:      {np.mean(recent_success)*100:>10.1f}%
Avg Chain Steps:   {np.mean(recent_chain):>10.1f}
Max Chain Steps:   {np.max(recent_chain):>10.0f}
Best Success Rate: {best_success_rate*100:>10.1f}%
Total Steps:       {total_steps:>10,}
Buffer Size:       {len(agent.replay_buffer):>10,}
"""
            axes[1, 1].axis('off')
            axes[1, 1].text(0.1, 0.5, stats_text, fontsize=12, family='monospace',
                           verticalalignment='center')
            
            plt.tight_layout()
            plt.savefig(f'{run_dir}/training_progress.png', dpi=100)
            plt.close()
    
    # Save final model
    torch.save({
        'actors': [actor.state_dict() for actor in agent.actors],
        'critics': [critic.state_dict() for critic in agent.critics],
        'episode': MAX_EPISODES,
    }, f'{run_dir}/checkpoints/final.pth')
    
    print(f"\n✓ Training complete! Best success rate: {best_success_rate*100:.1f}%")
    print(f"Results saved to {run_dir}/")

def test_maddpg(model_path, difficulty="easy", num_episodes=10):
    env = NetLinkEnv(render_mode="human", difficulty=difficulty)
    agent = MADDPGAgent(n_agents=env.NUM_DRONES, state_dim=11, action_dim=2)
    
    checkpoint = torch.load(model_path, map_location=device)
    for i in range(env.NUM_DRONES):
        agent.actors[i].load_state_dict(checkpoint['actors'][i])
    
    print(f"Testing MADDPG agent for {num_episodes} episodes...\n")
    
    successes = 0
    for ep in range(num_episodes):
        states, _ = env.reset()
        ep_reward = 0
        chain_steps = 0
        
        for step in range(MAX_STEPS):
            actions = agent.select_actions(states, add_noise=False)
            states, reward, terminated, truncated, info = env.step(actions)
            env.render()
            
            ep_reward += reward
            if info['chain_connected']:
                chain_steps += 1
            
            if terminated or truncated:
                break
        
        success = chain_steps > MAX_STEPS * 0.4
        if success:
            successes += 1
        status = "✓" if success else "✗"
        print(f"Episode {ep+1} {status}: Reward={ep_reward:.1f}, Chain={chain_steps}/{step+1}")
    
    print(f"\nOverall success rate: {successes/num_episodes*100:.1f}%")
    env.close()

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'runs/latest/checkpoints/best_model.pth'
        difficulty = sys.argv[3] if len(sys.argv) > 3 else 'easy'
        test_maddpg(model_path, difficulty=difficulty)
    else:
        difficulty = sys.argv[1] if len(sys.argv) > 1 else 'easy'
        train_maddpg(difficulty=difficulty)
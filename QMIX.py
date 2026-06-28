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
QMIX - ULTRA STABLE VERSION:
1. Reward clipping to prevent explosion
2. Huber loss instead of MSE
3. Much lower learning rate
4. Aggressive gradient clipping
5. Q-value clipping in network outputs
6. Better network initialization
"""

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Ultra-conservative hyperparameters
BUFFER_SIZE = 20000
BATCH_SIZE = 32
GAMMA = 0.95
LR = 0.0001  # Much lower LR
TARGET_UPDATE_INTERVAL = 500  # Less frequent updates
MAX_EPISODES = 5000
MAX_STEPS = 300
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY_EPISODES = 3000

ACTION_BINS = 5
N_ACTIONS = ACTION_BINS ** 2

# Critical: clip rewards to prevent explosion
REWARD_CLIP = 50.0

def discretize_action_space():
    """Create discrete action space"""
    actions = []
    values = np.linspace(-1, 1, ACTION_BINS)
    
    for vx in values:
        for vy in values:
            actions.append([vx, vy])
    
    return np.array(actions)

ACTION_SPACE = discretize_action_space()

class AgentQNetwork(nn.Module):
    """Ultra-stable Q-network with output clipping"""
    def __init__(self, state_dim, n_actions, hidden_dim=64):
        super(AgentQNetwork, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )
        
        # Small weight initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)  # Very small gain
                nn.init.constant_(m.bias, 0)
        
    def forward(self, state):
        q = self.net(state)
        # Clip Q-values to prevent explosion
        return torch.clamp(q, -100, 100)

class QMixer(nn.Module):
    """Ultra-stable mixing network"""
    def __init__(self, n_agents, state_dim, hidden_dim=32):
        super(QMixer, self).__init__()
        
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        
        # Smaller networks
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_agents * hidden_dim)
        )
        
        self.hyper_b1 = nn.Linear(state_dim, hidden_dim)
        
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Very small initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, agent_qs, global_state):
        batch_size = agent_qs.size(0)
        
        # Generate mixing weights (ensure positivity)
        w1 = torch.abs(self.hyper_w1(global_state))
        w1 = w1.view(batch_size, self.n_agents, self.hidden_dim)
        b1 = self.hyper_b1(global_state).view(batch_size, 1, self.hidden_dim)
        
        # First layer
        agent_qs = agent_qs.view(batch_size, 1, self.n_agents)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)
        
        # Second layer
        w2 = torch.abs(self.hyper_w2(global_state))
        w2 = w2.view(batch_size, self.hidden_dim, 1)
        b2 = self.hyper_b2(global_state).view(batch_size, 1, 1)
        
        q_tot = torch.bmm(hidden, w2) + b2
        q_tot = q_tot.view(batch_size, 1)
        
        # Aggressive clipping
        return torch.clamp(q_tot, -100, 100)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, states, actions, reward, next_states, done):
        self.buffer.append((states, actions, reward, next_states, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(device)
        actions = torch.LongTensor(np.array(actions)).to(device)
        rewards = torch.FloatTensor(np.array(rewards)).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(np.array(next_states)).to(device)
        dones = torch.FloatTensor(np.array(dones)).unsqueeze(1).to(device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)

class QMIXAgent:
    """Ultra-stable QMIX"""
    def __init__(self, n_agents, state_dim, n_actions):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.n_actions = n_actions
        
        # Networks
        self.agent_nets = [AgentQNetwork(state_dim, n_actions).to(device) 
                          for _ in range(n_agents)]
        self.target_agent_nets = [AgentQNetwork(state_dim, n_actions).to(device) 
                                 for _ in range(n_agents)]
        
        for i in range(n_agents):
            self.target_agent_nets[i].load_state_dict(self.agent_nets[i].state_dict())
        
        global_state_dim = state_dim * n_agents
        self.mixer = QMixer(n_agents, global_state_dim).to(device)
        self.target_mixer = QMixer(n_agents, global_state_dim).to(device)
        self.target_mixer.load_state_dict(self.mixer.state_dict())
        
        # Single optimizer for all parameters
        params = []
        for net in self.agent_nets:
            params += list(net.parameters())
        params += list(self.mixer.parameters())
        
        self.optimizer = optim.Adam(params, lr=LR)
        
        self.replay_buffer = ReplayBuffer(BUFFER_SIZE)
        self.epsilon = EPSILON_START
        self.update_counter = 0
        
    def get_epsilon(self, episode):
        if episode < EPSILON_DECAY_EPISODES:
            return EPSILON_START - (EPSILON_START - EPSILON_END) * (episode / EPSILON_DECAY_EPISODES)
        return EPSILON_END
    
    def select_actions(self, states, explore=True):
        actions = []
        
        for i in range(self.n_agents):
            if explore and random.random() < self.epsilon:
                action_idx = random.randint(0, self.n_actions - 1)
            else:
                state = torch.FloatTensor(states[i]).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    q_values = self.agent_nets[i](state)
                    action_idx = q_values.argmax(dim=1).item()
            
            actions.append(action_idx)
        
        continuous_actions = np.array([ACTION_SPACE[a] for a in actions])
        
        return actions, continuous_actions
    
    def update(self, batch_size):
        if len(self.replay_buffer) < batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        batch_size_actual = states.shape[0]
        
        # Flatten for mixer
        global_states = states.view(batch_size_actual, -1)
        next_global_states = next_states.view(batch_size_actual, -1)
        
        # Compute current Q values
        agent_qs = []
        for i in range(self.n_agents):
            q = self.agent_nets[i](states[:, i, :])
            q_taken = q.gather(1, actions[:, i:i+1])
            agent_qs.append(q_taken)
        
        agent_qs = torch.cat(agent_qs, dim=1)
        q_tot = self.mixer(agent_qs, global_states)
        
        # Compute target Q values
        with torch.no_grad():
            target_agent_qs = []
            for i in range(self.n_agents):
                q_next = self.target_agent_nets[i](next_states[:, i, :])
                q_max = q_next.max(dim=1, keepdim=True)[0]
                target_agent_qs.append(q_max)
            
            target_agent_qs = torch.cat(target_agent_qs, dim=1)
            target_q_tot = self.target_mixer(target_agent_qs, next_global_states)
            
            # CRITICAL: Clip rewards to prevent explosion
            clipped_rewards = torch.clamp(rewards, -REWARD_CLIP, REWARD_CLIP)
            y = clipped_rewards + GAMMA * target_q_tot * (1 - dones)
            y = torch.clamp(y, -100, 100)
        
        # Huber loss (more robust than MSE)
        loss = F.smooth_l1_loss(q_tot, y.detach())
        
        # Add small L2 regularization
        l2_reg = 0
        for net in self.agent_nets:
            for param in net.parameters():
                l2_reg += torch.norm(param)
        l2_reg += torch.norm(torch.cat([p.flatten() for p in self.mixer.parameters()]))
        loss = loss + 1e-6 * l2_reg
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Aggressive gradient clipping
        for net in self.agent_nets:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(self.mixer.parameters(), 1.0)
        
        self.optimizer.step()
        
        self.update_counter += 1
        
        # Hard target update
        if self.update_counter % TARGET_UPDATE_INTERVAL == 0:
            self.update_target_networks()
        
        return loss.item()
    
    def update_target_networks(self):
        for i in range(self.n_agents):
            self.target_agent_nets[i].load_state_dict(self.agent_nets[i].state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

def train_qmix(difficulty="easy", run_name=None):
    if run_name is None:
        run_name = f"qmix_stable_{difficulty}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    run_dir = f"runs/{run_name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(f"{run_dir}/checkpoints", exist_ok=True)
    
    env = NetLinkEnv(difficulty=difficulty)
    agent = QMIXAgent(n_agents=env.NUM_DRONES, state_dim=11, n_actions=N_ACTIONS)
    
    episode_rewards = []
    success_rates = []
    losses = []
    chain_steps_history = []
    
    print("=" * 100)
    print(f"QMIX ULTRA-STABLE - PROJECT NET-LINK")
    print(f"Run: {run_name} | Device: {device} | Difficulty: {difficulty.upper()}")
    print(f"Discrete Actions: {N_ACTIONS} | LR: {LR} | Reward Clip: ±{REWARD_CLIP}")
    print("=" * 100)
    
    best_success_rate = 0
    
    for episode in range(MAX_EPISODES):
        states, _ = env.reset()
        episode_reward = 0
        chain_connected_steps = 0
        episode_losses = []
        
        agent.epsilon = agent.get_epsilon(episode)
        
        for step in range(MAX_STEPS):
            action_indices, continuous_actions = agent.select_actions(states, explore=True)
            
            next_states, reward, terminated, truncated, info = env.step(continuous_actions)
            
            # Clip reward before storing
            clipped_reward = np.clip(reward, -REWARD_CLIP, REWARD_CLIP)
            agent.replay_buffer.push(states, action_indices, clipped_reward, next_states, terminated)
            
            # Update after warmup
            if len(agent.replay_buffer) >= 1000:
                loss = agent.update(BATCH_SIZE)
                if loss is not None:
                    episode_losses.append(loss)
            
            states = next_states
            episode_reward += reward
            
            if info['chain_connected']:
                chain_connected_steps += 1
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        success = chain_connected_steps > MAX_STEPS * 0.4
        success_rates.append(1 if success else 0)
        chain_steps_history.append(chain_connected_steps)
        
        if episode_losses:
            losses.append(np.mean(episode_losses))
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_success = np.mean(success_rates[-100:])
            avg_chain = np.mean(chain_steps_history[-100:])
            avg_loss = np.mean(losses[-10:]) if len(losses) >= 10 else 0
            
            status = "✓" if success else "✗"
            print(f"Ep {episode+1:5d} {status} | "
                  f"R: {episode_reward:7.1f} | "
                  f"R_avg: {avg_reward:7.1f} | "
                  f"Success: {avg_success*100:5.1f}% | "
                  f"Chain: {chain_connected_steps:3d}/{step+1:3d} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Loss: {avg_loss:.3f}")
            
            if avg_success > best_success_rate:
                best_success_rate = avg_success
                checkpoint = {
                    'agent_nets': [net.state_dict() for net in agent.agent_nets],
                    'mixer': agent.mixer.state_dict(),
                    'episode': episode,
                    'success_rate': avg_success
                }
                torch.save(checkpoint, f'{run_dir}/checkpoints/best_model.pth')
        
        if (episode + 1) % 200 == 0:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            axes[0, 0].plot(episode_rewards, alpha=0.3, label='Raw')
            if len(episode_rewards) >= 50:
                smooth = np.convolve(episode_rewards, np.ones(50)/50, mode='valid')
                axes[0, 0].plot(range(49, len(episode_rewards)), smooth, linewidth=2, label='Smoothed')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            if len(success_rates) >= 100:
                success_smooth = np.convolve(success_rates, np.ones(100)/100, mode='valid')
                axes[0, 1].plot(success_smooth, linewidth=2, color='green')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Success Rate')
            axes[0, 1].set_title('Success Rate (100-ep moving avg)')
            axes[0, 1].set_ylim([0, 1])
            axes[0, 1].grid(True, alpha=0.3)
            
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
            
            # Loss plot
            if len(losses) > 0:
                axes[1, 1].plot(losses, alpha=0.7, label='Loss')
                if len(losses) >= 50:
                    smooth = np.convolve(losses, np.ones(50)/50, mode='valid')
                    axes[1, 1].plot(range(49, len(losses)), smooth, linewidth=2, label='Smoothed')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].set_title('Training Loss')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_yscale('log')
            
            plt.tight_layout()
            plt.savefig(f'{run_dir}/training_progress.png', dpi=100)
            plt.close()
    
    torch.save({
        'agent_nets': [net.state_dict() for net in agent.agent_nets],
        'mixer': agent.mixer.state_dict(),
        'episode': MAX_EPISODES
    }, f'{run_dir}/checkpoints/final.pth')
    
    print(f"\n✓ Training complete! Best success rate: {best_success_rate*100:.1f}%")
    print(f"Results saved to {run_dir}/")
    
    np.save(f'{run_dir}/action_space.npy', ACTION_SPACE)

def test_qmix(model_path, difficulty="easy", num_episodes=10):
    env = NetLinkEnv(render_mode="human", difficulty=difficulty)
    agent = QMIXAgent(n_agents=env.NUM_DRONES, state_dim=11, n_actions=N_ACTIONS)
    
    checkpoint = torch.load(model_path, map_location=device)
    for i in range(env.NUM_DRONES):
        agent.agent_nets[i].load_state_dict(checkpoint['agent_nets'][i])
    
    print(f"Testing QMIX agent for {num_episodes} episodes...\n")
    agent.epsilon = 0.0
    
    successes = 0
    for ep in range(num_episodes):
        states, _ = env.reset()
        ep_reward = 0
        chain_steps = 0
        
        for step in range(MAX_STEPS):
            _, continuous_actions = agent.select_actions(states, explore=False)
            states, reward, terminated, truncated, info = env.step(continuous_actions)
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
        test_qmix(model_path, difficulty=difficulty)
    else:
        difficulty = sys.argv[1] if len(sys.argv) > 1 else 'easy'
        train_qmix(difficulty=difficulty)
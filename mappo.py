import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from environment import NetLinkEnv
from collections import deque
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
import time

# --- MAPPO Training Hyperparameters ---
LR_ACTOR = 0.0003
LR_CRITIC = 0.001
GAMMA = 0.99
GAE_LAMBDA = 0.95
K_EPOCHS = 10
EPS_CLIP = 0.2
ACTION_STD_INIT = 0.6
MIN_ACTION_STD = 0.05
STD_DECAY_RATE = 0.05
STD_DECAY_FREQ = 5000
MAX_TRAINING_STEPS = 1_500_000
UPDATE_TIMESTEP = 2000
SAVE_FREQ = 25000
LOG_FREQ = 5

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

class MAPPOActor(nn.Module):
    """Decentralized actor - each agent has its own policy based on local observations"""
    def __init__(self, obs_dim, action_dim, action_std_init):
        super(MAPPOActor, self).__init__()
        
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Tanh()
        )
        
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)
        
    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.action_var.shape[0],), 
                                     new_action_std * new_action_std).to(device)
    
    def forward(self, obs):
        return self.actor(obs)
    
    def act(self, obs):
        """Sample action from policy"""
        action_mean = self.forward(obs)
        dist = Normal(action_mean, torch.sqrt(self.action_var))
        
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        
        return action.detach(), action_logprob.detach()
    
    def evaluate(self, obs, action):
        """Evaluate actions for policy update"""
        action_mean = self.forward(obs)
        action_var = self.action_var.expand_as(action_mean)
        
        dist = Normal(action_mean, torch.sqrt(action_var))
        
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        
        return action_logprobs, dist_entropy

class MAPPOCritic(nn.Module):
    """Centralized critic - uses global state information"""
    def __init__(self, global_state_dim):
        super(MAPPOCritic, self).__init__()
        
        self.critic = nn.Sequential(
            nn.Linear(global_state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
    def forward(self, global_state):
        return self.critic(global_state)

class MAPPORolloutBuffer:
    """Buffer for storing trajectories with separate agent observations"""
    def __init__(self, num_agents):
        self.num_agents = num_agents
        self.actions = [[] for _ in range(num_agents)]
        self.observations = [[] for _ in range(num_agents)]
        self.logprobs = [[] for _ in range(num_agents)]
        self.global_states = []
        self.rewards = []
        self.is_terminals = []
    
    def clear(self):
        for i in range(self.num_agents):
            del self.actions[i][:]
            del self.observations[i][:]
            del self.logprobs[i][:]
        del self.global_states[:]
        del self.rewards[:]
        del self.is_terminals[:]

class MAPPO:
    """Multi-Agent PPO with centralized critic and decentralized actors"""
    def __init__(self, num_agents, obs_dim, action_dim, action_std_init):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_std = action_std_init
        
        # Create separate actor for each agent (parameter sharing)
        # In this implementation, all agents share the same actor network
        self.actor = MAPPOActor(obs_dim, action_dim, action_std_init).to(device)
        self.actor_old = MAPPOActor(obs_dim, action_dim, action_std_init).to(device)
        self.actor_old.load_state_dict(self.actor.state_dict())
        
        # Centralized critic uses global state (all agents' observations)
        global_state_dim = num_agents * obs_dim
        self.critic = MAPPOCritic(global_state_dim).to(device)
        self.critic_old = MAPPOCritic(global_state_dim).to(device)
        self.critic_old.load_state_dict(self.critic.state_dict())
        
        # Separate optimizers for actor and critic
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)
        
        self.buffer = MAPPORolloutBuffer(num_agents)
        self.mse_loss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.actor.set_action_std(new_action_std)
        self.actor_old.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        self.action_std = max(self.action_std - action_std_decay_rate, min_action_std)
        self.set_action_std(self.action_std)

    def select_action(self, observations):
        """
        Select actions for all agents
        observations: (num_agents, obs_dim) numpy array
        returns: (num_agents, action_dim) numpy array
        """
        actions = []
        action_logprobs = []
        
        with torch.no_grad():
            # Process each agent's observation
            for i in range(self.num_agents):
                obs = torch.FloatTensor(observations[i]).to(device)
                action, action_logprob = self.actor_old.act(obs)
                
                actions.append(action)
                action_logprobs.append(action_logprob)
                
                # Store in buffer
                self.buffer.observations[i].append(obs)
                self.buffer.actions[i].append(action)
                self.buffer.logprobs[i].append(action_logprob)
        
        # Store global state (flattened observations)
        global_state = torch.FloatTensor(observations.flatten()).to(device)
        self.buffer.global_states.append(global_state)
        
        # Stack actions into array
        actions_array = torch.stack(actions).cpu().numpy()
        
        return actions_array

    def update(self):
        """Update policy using MAPPO algorithm"""
        # Compute returns and advantages using GAE
        rewards = []
        discounted_reward = 0
        
        for reward, is_terminal in zip(reversed(self.buffer.rewards), 
                                       reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (GAMMA * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalize rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        # Prepare data for training
        # Global states for critic
        old_global_states = torch.stack(self.buffer.global_states, dim=0).detach()
        
        # Per-agent data for actor
        old_observations = []
        old_actions = []
        old_logprobs = []
        
        for i in range(self.num_agents):
            old_observations.append(torch.stack(self.buffer.observations[i], dim=0).detach())
            old_actions.append(torch.stack(self.buffer.actions[i], dim=0).detach())
            old_logprobs.append(torch.stack(self.buffer.logprobs[i], dim=0).detach())
        
        # Training loop
        total_actor_loss = 0
        total_critic_loss = 0
        
        for _ in range(K_EPOCHS):
            # --- Critic Update (Centralized) ---
            state_values = self.critic(old_global_states).squeeze()
            critic_loss = self.mse_loss(state_values, rewards)
            
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()
            
            total_critic_loss += critic_loss.item()
            
            # --- Actor Update (Decentralized) ---
            # Compute advantages using centralized value function
            with torch.no_grad():
                advantages = rewards - self.critic_old(old_global_states).squeeze()
            
            actor_loss_sum = 0
            entropy_sum = 0
            
            # Update each agent's policy
            for i in range(self.num_agents):
                # Evaluate actions
                logprobs, dist_entropy = self.actor.evaluate(
                    old_observations[i], 
                    old_actions[i]
                )
                
                # Calculate ratios
                ratios = torch.exp(logprobs - old_logprobs[i])
                
                # Surrogate loss
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1-EPS_CLIP, 1+EPS_CLIP) * advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -0.01 * dist_entropy.mean()
                
                actor_loss_sum += actor_loss + entropy_loss
                entropy_sum += dist_entropy.mean().item()
            
            # Average actor loss across agents
            actor_loss_final = actor_loss_sum / self.num_agents
            
            self.actor_optimizer.zero_grad()
            actor_loss_final.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()
            
            total_actor_loss += actor_loss_final.item()
        
        # Copy new weights to old policies
        self.actor_old.load_state_dict(self.actor.state_dict())
        self.critic_old.load_state_dict(self.critic.state_dict())
        
        self.buffer.clear()
        
        return total_actor_loss / K_EPOCHS, total_critic_loss / K_EPOCHS

class AdvancedMetricsTracker:
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.rewards = deque(maxlen=window_size)
        self.chain_steps = deque(maxlen=window_size)
        self.episode_lengths = deque(maxlen=window_size)
        self.success_rate = deque(maxlen=window_size)
        self.min_batteries = deque(maxlen=window_size)
        self.collisions = deque(maxlen=window_size)
        self.distances_traveled = deque(maxlen=window_size)
        
        self.all_rewards = []
        self.all_success_rates = []
        self.all_steps = []
        
    def update(self, reward, info, ep_length):
        self.rewards.append(reward)
        self.chain_steps.append(info['metrics']['chain_connected_steps'])
        self.episode_lengths.append(ep_length)
        self.success_rate.append(1 if info['metrics']['chain_connected_steps'] > ep_length/2 else 0)
        self.min_batteries.append(info['metrics']['min_battery'])
        self.collisions.append(info['metrics']['collision_count'])
        self.distances_traveled.append(info['metrics']['total_distance_traveled'])
    
    def get_stats(self):
        return {
            'avg_reward': np.mean(self.rewards) if self.rewards else 0,
            'max_reward': np.max(self.rewards) if self.rewards else 0,
            'min_reward': np.min(self.rewards) if self.rewards else 0,
            'avg_chain_steps': np.mean(self.chain_steps) if self.chain_steps else 0,
            'avg_episode_length': np.mean(self.episode_lengths) if self.episode_lengths else 0,
            'success_rate': np.mean(self.success_rate) if self.success_rate else 0,
            'avg_min_battery': np.mean(self.min_batteries) if self.min_batteries else 0,
            'avg_collisions': np.mean(self.collisions) if self.collisions else 0,
            'avg_distance': np.mean(self.distances_traveled) if self.distances_traveled else 0
        }
    
    def save_checkpoint_stats(self, step):
        stats = self.get_stats()
        self.all_rewards.append(stats['avg_reward'])
        self.all_success_rates.append(stats['success_rate'])
        self.all_steps.append(step)

def train(difficulty="easy", load_checkpoint=None, run_name=None):
    """MAPPO Training with comprehensive logging"""
    if run_name is None:
        run_name = f"mappo_netlink_{difficulty}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    run_dir = f"runs/{run_name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(f"{run_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{run_dir}/plots", exist_ok=True)
    
    config = {
        'algorithm': 'MAPPO',
        'difficulty': difficulty,
        'num_agents': 5,
        'max_steps': MAX_TRAINING_STEPS,
        'update_timestep': UPDATE_TIMESTEP,
        'lr_actor': LR_ACTOR,
        'lr_critic': LR_CRITIC,
        'gamma': GAMMA,
        'device': str(device),
        'start_time': datetime.now().isoformat()
    }
    
    with open(f"{run_dir}/config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    env = NetLinkEnv(difficulty=difficulty)
    mappo_agent = MAPPO(
        num_agents=5,
        obs_dim=11,
        action_dim=2,
        action_std_init=ACTION_STD_INIT
    )
    
    start_step = 0
    if load_checkpoint and os.path.exists(load_checkpoint):
        checkpoint = torch.load(load_checkpoint, map_location=device)
        mappo_agent.actor.load_state_dict(checkpoint['actor'])
        mappo_agent.actor_old.load_state_dict(checkpoint['actor'])
        mappo_agent.critic.load_state_dict(checkpoint['critic'])
        mappo_agent.critic_old.load_state_dict(checkpoint['critic'])
        mappo_agent.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        mappo_agent.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        start_step = checkpoint.get('step', 0)
        print(f"✓ Loaded checkpoint from step {start_step}")
    
    metrics_tracker = AdvancedMetricsTracker()
    time_step = start_step
    i_episode = 0
    start_time = time.time()
    
    print("=" * 100)
    print(f"PROJECT NET-LINK: MAPPO TRAINING (1.5M STEPS)")
    print(f"Algorithm: Multi-Agent PPO (Centralized Critic + Decentralized Actors)")
    print(f"Run Name: {run_name}")
    print(f"Device: {device} | Difficulty: {difficulty.upper()}")
    print(f"Checkpoints: {run_dir}/checkpoints/")
    print("=" * 100)

    while time_step < MAX_TRAINING_STEPS:
        state, _ = env.reset()
        current_ep_reward = 0
        ep_length = 0

        for t in range(1, env.max_steps + 1):
            # Select actions for all agents
            actions = mappo_agent.select_action(state)
            
            # Step environment
            state, reward, terminated, truncated, info = env.step(actions)
            
            # Store reward and terminal flag
            mappo_agent.buffer.rewards.append(reward)
            mappo_agent.buffer.is_terminals.append(terminated)

            time_step += 1
            ep_length += 1
            current_ep_reward += reward

            # Update policy
            if time_step % UPDATE_TIMESTEP == 0:
                actor_loss, critic_loss = mappo_agent.update()
                
            # Decay action std
            if time_step % STD_DECAY_FREQ == 0:
                mappo_agent.decay_action_std(STD_DECAY_RATE, MIN_ACTION_STD)
                
            # Save checkpoint
            if time_step % SAVE_FREQ == 0:
                checkpoint = {
                    'actor': mappo_agent.actor.state_dict(),
                    'critic': mappo_agent.critic.state_dict(),
                    'actor_optimizer': mappo_agent.actor_optimizer.state_dict(),
                    'critic_optimizer': mappo_agent.critic_optimizer.state_dict(),
                    'step': time_step,
                    'episode': i_episode
                }
                torch.save(checkpoint, f'{run_dir}/checkpoints/step_{time_step}.pth')
                
                metrics_tracker.save_checkpoint_stats(time_step)
                stats = metrics_tracker.get_stats()
                
                elapsed = time.time() - start_time
                steps_per_sec = time_step / elapsed
                remaining_steps = MAX_TRAINING_STEPS - time_step
                eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
                eta_hours = eta_seconds / 3600
                
                print(f"\n{'='*100}")
                print(f"CHECKPOINT | Step: {time_step:8d}/{MAX_TRAINING_STEPS} ({time_step/MAX_TRAINING_STEPS*100:.1f}%)")
                print(f"Time Elapsed: {elapsed/3600:.2f}h | ETA: {eta_hours:.2f}h | Speed: {steps_per_sec:.1f} steps/sec")
                print(f"Action Std: {mappo_agent.action_std:.4f}")
                print(f"{'='*100}")
                
                plot_training_progress(metrics_tracker, run_dir, time_step)
            
            if terminated or truncated:
                break
        
        metrics_tracker.update(current_ep_reward, info, ep_length)
        i_episode += 1
        
        if i_episode % LOG_FREQ == 0:
            stats = metrics_tracker.get_stats()
            print(f"Ep {i_episode:5d} | Step {time_step:8d} | "
                  f"Reward: {stats['avg_reward']:8.1f} | "
                  f"Success: {stats['success_rate']*100:5.1f}% | "
                  f"Chain: {stats['avg_chain_steps']:6.1f} | "
                  f"Battery: {stats['avg_min_battery']*100:5.1f}%")

    print("\n" + "="*100)
    print("TRAINING COMPLETE!")
    print("="*100)
    
    torch.save({
        'actor': mappo_agent.actor.state_dict(),
        'critic': mappo_agent.critic.state_dict(),
        'actor_optimizer': mappo_agent.actor_optimizer.state_dict(),
        'critic_optimizer': mappo_agent.critic_optimizer.state_dict(),
        'step': time_step,
        'episode': i_episode
    }, f'{run_dir}/checkpoints/final.pth')
    
    plot_training_progress(metrics_tracker, run_dir, time_step, final=True)
    
    with open(f"{run_dir}/training_log.json", 'w') as f:
        json.dump({
            'algorithm': 'MAPPO',
            'total_episodes': i_episode,
            'total_steps': time_step,
            'training_time_hours': (time.time() - start_time) / 3600,
            'final_stats': stats,
            'all_checkpoints': metrics_tracker.all_steps
        }, f, indent=2)
    
    print(f"\n✓ All results saved to: {run_dir}/")
    print(f"✓ Final model: {run_dir}/checkpoints/final.pth")
    print(f"✓ Training plots: {run_dir}/plots/")

def plot_training_progress(tracker, run_dir, current_step, final=False):
    """Generate comprehensive training plots"""
    if not tracker.all_steps:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].plot(tracker.all_steps, tracker.all_rewards, linewidth=2)
    axes[0, 0].set_xlabel('Training Steps')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('MAPPO Training Progress: Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(tracker.all_steps, [s*100 for s in tracker.all_success_rates], 
                    linewidth=2, color='green')
    axes[0, 1].set_xlabel('Training Steps')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].set_title('MAPPO Training Progress: Success Rate')
    axes[0, 1].grid(True, alpha=0.3)
    
    stats = tracker.get_stats()
    metrics_names = ['Reward', 'Success %', 'Chain Steps', 'Collisions']
    metrics_values = [
        stats['avg_reward']/100,
        stats['success_rate']*100,
        stats['avg_chain_steps']/5,
        stats['avg_collisions']
    ]
    
    axes[1, 0].bar(metrics_names, metrics_values)
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].set_title(f'Recent Performance (Last 100 Episodes)')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    axes[1, 1].axis('off')
    summary_text = f"""
    MAPPO TRAINING SUMMARY
    ══════════════════════════════════════
    Current Step: {current_step:,} / 1,500,000
    Progress: {current_step/1_500_000*100:.1f}%
    
    RECENT PERFORMANCE (100 ep window):
    ──────────────────────────────────────
    Avg Reward:        {stats['avg_reward']:>10.1f}
    Success Rate:      {stats['success_rate']*100:>10.1f}%
    Avg Chain Steps:   {stats['avg_chain_steps']:>10.1f}
    Min Battery:       {stats['avg_min_battery']*100:>10.1f}%
    Avg Collisions:    {stats['avg_collisions']:>10.1f}
    
    PEAK PERFORMANCE:
    ──────────────────────────────────────
    Best Reward:       {stats['max_reward']:>10.1f}
    Worst Reward:      {stats['min_reward']:>10.1f}
    """
    
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                    verticalalignment='center')
    
    plt.tight_layout()
    
    if final:
        plt.savefig(f'{run_dir}/plots/final_training_curves.png', dpi=150)
    else:
        plt.savefig(f'{run_dir}/plots/progress_step_{current_step}.png', dpi=100)
    
    plt.close()

def test(model_path, num_episodes=10, difficulty="easy"):
    """Test MAPPO agent with visualization"""
    env = NetLinkEnv(render_mode="human", difficulty=difficulty)
    mappo_agent = MAPPO(
        num_agents=5,
        obs_dim=11,
        action_dim=2,
        action_std_init=0.05
    )
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        mappo_agent.actor.load_state_dict(checkpoint['actor'])
        mappo_agent.actor_old.load_state_dict(checkpoint['actor'])
        print(f"✓ Loaded MAPPO model from {model_path}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    results = []
    
    print("\n" + "="*80)
    print("TESTING MAPPO AGENT")
    print("="*80 + "\n")
    
    for ep in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0
        chain_steps = 0
        
        while True:
            with torch.no_grad():
                actions = []
                for i in range(5):
                    obs_tensor = torch.FloatTensor(state[i]).to(device)
                    action_mean = mappo_agent.actor(obs_tensor)
                    actions.append(action_mean.cpu().numpy())
                actions = np.array(actions)
            
            state, reward, terminated, truncated, info = env.step(actions)
            env.render()
            ep_reward += reward
            
            if info['chain_connected']:
                chain_steps += 1
            
            if terminated or truncated:
                result = {
                    'episode': ep + 1,
                    'reward': ep_reward,
                    'chain_steps': chain_steps,
                    'success': chain_steps > 250,
                    'metrics': info['metrics']
                }
                results.append(result)
                
                print(f"Episode {ep+1:2d} | "
                      f"Reward: {ep_reward:8.1f} | "
                      f"Chain: {chain_steps:3d}/500 ({chain_steps/5:.1f}%) | "
                      f"Battery: {info['metrics']['min_battery']*100:5.1f}% | "
                      f"Collisions: {info['metrics']['collision_count']:3d}")
                break
    
    avg_reward = np.mean([r['reward'] for r in results])
    success_rate = np.mean([r['success'] for r in results])
    
    print("\n" + "="*80)
    print("MAPPO TEST SUMMARY")
    print("="*80)
    print(f"Episodes: {num_episodes}")
    print(f"Average Reward: {avg_reward:.1f}")
    print(f"Success Rate: {success_rate*100:.1f}%")
    print("="*80 + "\n")
    
    env.close()

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'runs/latest/checkpoints/final.pth'
        difficulty = sys.argv[3] if len(sys.argv) > 3 else 'easy'
        test(model_path=model_path, difficulty=difficulty)
    else:
        difficulty = sys.argv[1] if len(sys.argv) > 1 else 'easy'
        run_name = sys.argv[2] if len(sys.argv) > 2 else None
        train(difficulty=difficulty, run_name=run_name)
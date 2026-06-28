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

# --- Extended Training Hyperparameters ---
LR_ACTOR = 0.0003
LR_CRITIC = 0.001
GAMMA = 0.99
GAE_LAMBDA = 0.95
K_EPOCHS = 10
EPS_CLIP = 0.2
ACTION_STD_INIT = 0.6
MIN_ACTION_STD = 0.05  # Lower minimum for better convergence
STD_DECAY_RATE = 0.05
STD_DECAY_FREQ = 5000  # Decay less frequently for stability
MAX_TRAINING_STEPS = 1_500_000  # 1.5M steps
UPDATE_TIMESTEP = 2000
SAVE_FREQ = 25000  # Save every 25k steps
LOG_FREQ = 5  # Log every 5 episodes

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, action_std_init):
        super(PPOActorCritic, self).__init__()
        
        # Actor Network - Deeper for complex coordination
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Tanh()
        )
        
        # Critic Network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)
        
    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.action_var.shape[0],), 
                                     new_action_std * new_action_std).to(device)
    
    def forward(self):
        raise NotImplementedError
    
    def act(self, state):
        action_mean = self.actor(state)
        dist = Normal(action_mean, torch.sqrt(self.action_var))
        
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        
        return action.detach(), action_logprob.detach()
    
    def evaluate(self, state, action):
        action_mean = self.actor(state)
        action_var = self.action_var.expand_as(action_mean)
        
        dist = Normal(action_mean, torch.sqrt(action_var))
        
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

class PPO:
    def __init__(self, state_dim, action_dim, action_std_init):
        self.action_std = action_std_init
        
        self.policy = PPOActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.optimizer = optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': LR_ACTOR},
            {'params': self.policy.critic.parameters(), 'lr': LR_CRITIC}
        ])
        
        self.policy_old = PPOActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.buffer = RolloutBuffer()
        self.mse_loss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.policy_old.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        self.action_std = max(self.action_std - action_std_decay_rate, min_action_std)
        self.set_action_std(self.action_std)

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
            
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        
        return action.cpu().numpy()

    def update(self):
        rewards = []
        discounted_reward = 0
        
        for reward, is_terminal in zip(reversed(self.buffer.rewards), 
                                       reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (GAMMA * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.buffer.states, dim=0).view(-1, 11).detach()
        old_actions = torch.stack(self.buffer.actions, dim=0).view(-1, 2).detach()
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).view(-1).detach()
        rewards = rewards.view(-1).detach()

        total_loss = 0
        for _ in range(K_EPOCHS):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)
            
            advantages = rewards - state_values.detach()
            ratios = torch.exp(logprobs - old_logprobs.detach())

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-EPS_CLIP, 1+EPS_CLIP) * advantages

            loss = -torch.min(surr1, surr2) + 0.5*self.mse_loss(state_values, rewards) - 0.01*dist_entropy
            
            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            
            total_loss += loss.mean().item()
            
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()
        
        return total_loss / K_EPOCHS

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
        
        # Long-term tracking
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
    """
    Extended training with comprehensive logging
    """
    # Create run directory
    if run_name is None:
        run_name = f"netlink_{difficulty}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    run_dir = f"runs/{run_name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(f"{run_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{run_dir}/plots", exist_ok=True)
    
    # Save training config
    config = {
        'difficulty': difficulty,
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
    ppo_agent = PPO(state_dim=11, action_dim=2, action_std_init=ACTION_STD_INIT)
    
    start_step = 0
    if load_checkpoint and os.path.exists(load_checkpoint):
        checkpoint = torch.load(load_checkpoint, map_location=device)
        ppo_agent.policy.load_state_dict(checkpoint['policy'])
        ppo_agent.policy_old.load_state_dict(checkpoint['policy'])
        ppo_agent.optimizer.load_state_dict(checkpoint['optimizer'])
        start_step = checkpoint.get('step', 0)
        print(f"✓ Loaded checkpoint from step {start_step}")
    
    metrics_tracker = AdvancedMetricsTracker()
    time_step = start_step
    i_episode = 0
    start_time = time.time()
    
    print("=" * 100)
    print(f"PROJECT NET-LINK: EXTENDED TRAINING (1.5M STEPS)")
    print(f"Run Name: {run_name}")
    print(f"Device: {device} | Difficulty: {difficulty.upper()}")
    print(f"Checkpoints: {run_dir}/checkpoints/")
    print("=" * 100)

    while time_step < MAX_TRAINING_STEPS:
        state, _ = env.reset()
        current_ep_reward = 0
        ep_length = 0

        for t in range(1, env.max_steps + 1):
            action = ppo_agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            
            for _ in range(env.NUM_DRONES):
                ppo_agent.buffer.rewards.append(reward)
                ppo_agent.buffer.is_terminals.append(terminated)

            time_step += 1
            ep_length += 1
            current_ep_reward += reward

            # Update policy
            if time_step % UPDATE_TIMESTEP == 0:
                loss = ppo_agent.update()
                
            # Decay action std
            if time_step % STD_DECAY_FREQ == 0:
                ppo_agent.decay_action_std(STD_DECAY_RATE, MIN_ACTION_STD)
                
            # Save checkpoint
            if time_step % SAVE_FREQ == 0:
                checkpoint = {
                    'policy': ppo_agent.policy.state_dict(),
                    'optimizer': ppo_agent.optimizer.state_dict(),
                    'step': time_step,
                    'episode': i_episode
                }
                torch.save(checkpoint, f'{run_dir}/checkpoints/step_{time_step}.pth')
                
                # Save metrics
                metrics_tracker.save_checkpoint_stats(time_step)
                stats = metrics_tracker.get_stats()
                
                # Calculate time estimates
                elapsed = time.time() - start_time
                steps_per_sec = time_step / elapsed
                remaining_steps = MAX_TRAINING_STEPS - time_step
                eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
                eta_hours = eta_seconds / 3600
                
                print(f"\n{'='*100}")
                print(f"CHECKPOINT | Step: {time_step:8d}/{MAX_TRAINING_STEPS} ({time_step/MAX_TRAINING_STEPS*100:.1f}%)")
                print(f"Time Elapsed: {elapsed/3600:.2f}h | ETA: {eta_hours:.2f}h | Speed: {steps_per_sec:.1f} steps/sec")
                print(f"Action Std: {ppo_agent.action_std:.4f}")
                print(f"{'='*100}")
                
                # Plot and save progress
                plot_training_progress(metrics_tracker, run_dir, time_step)
            
            if terminated or truncated:
                break
        
        # Update metrics
        metrics_tracker.update(current_ep_reward, info, ep_length)
        i_episode += 1
        
        # Regular logging
        if i_episode % LOG_FREQ == 0:
            stats = metrics_tracker.get_stats()
            print(f"Ep {i_episode:5d} | Step {time_step:8d} | "
                  f"Reward: {stats['avg_reward']:8.1f} | "
                  f"Success: {stats['success_rate']*100:5.1f}% | "
                  f"Chain: {stats['avg_chain_steps']:6.1f} | "
                  f"Battery: {stats['avg_min_battery']*100:5.1f}%")

    # Final save
    print("\n" + "="*100)
    print("TRAINING COMPLETE!")
    print("="*100)
    
    torch.save({
        'policy': ppo_agent.policy.state_dict(),
        'optimizer': ppo_agent.optimizer.state_dict(),
        'step': time_step,
        'episode': i_episode
    }, f'{run_dir}/checkpoints/final.pth')
    
    # Final plots
    plot_training_progress(metrics_tracker, run_dir, time_step, final=True)
    
    # Save training log
    with open(f"{run_dir}/training_log.json", 'w') as f:
        json.dump({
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
    
    # Reward curve
    axes[0, 0].plot(tracker.all_steps, tracker.all_rewards, linewidth=2)
    axes[0, 0].set_xlabel('Training Steps')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('Training Progress: Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Success rate
    axes[0, 1].plot(tracker.all_steps, [s*100 for s in tracker.all_success_rates], 
                    linewidth=2, color='green')
    axes[0, 1].set_xlabel('Training Steps')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].set_title('Training Progress: Success Rate')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Recent performance (window)
    stats = tracker.get_stats()
    metrics_names = ['Reward', 'Success %', 'Chain Steps', 'Collisions']
    metrics_values = [
        stats['avg_reward']/100,  # Scale for visibility
        stats['success_rate']*100,
        stats['avg_chain_steps']/5,  # Scale
        stats['avg_collisions']
    ]
    
    axes[1, 0].bar(metrics_names, metrics_values)
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].set_title(f'Recent Performance (Last 100 Episodes)')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Performance summary text
    axes[1, 1].axis('off')
    summary_text = f"""
    TRAINING SUMMARY
    ═══════════════════════════════════
    Current Step: {current_step:,} / 1,500,000
    Progress: {current_step/1_500_000*100:.1f}%
    
    RECENT PERFORMANCE (100 ep window):
    ───────────────────────────────────
    Avg Reward:        {stats['avg_reward']:>10.1f}
    Success Rate:      {stats['success_rate']*100:>10.1f}%
    Avg Chain Steps:   {stats['avg_chain_steps']:>10.1f}
    Min Battery:       {stats['avg_min_battery']*100:>10.1f}%
    Avg Collisions:    {stats['avg_collisions']:>10.1f}
    
    PEAK PERFORMANCE:
    ───────────────────────────────────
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
    """Test with detailed analysis"""
    env = NetLinkEnv(render_mode="human", difficulty=difficulty)
    ppo_agent = PPO(state_dim=11, action_dim=2, action_std_init=0.05)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        ppo_agent.policy.load_state_dict(checkpoint['policy'])
        ppo_agent.policy_old.load_state_dict(checkpoint['policy'])
        print(f"✓ Loaded model from {model_path}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    results = []
    
    print("\n" + "="*80)
    print("TESTING TRAINED AGENT")
    print("="*80 + "\n")
    
    for ep in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0
        chain_steps = 0
        
        while True:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(device)
                action_mean = ppo_agent.policy.actor(state_tensor)
                action = action_mean.cpu().numpy()
            
            state, reward, terminated, truncated, info = env.step(action)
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
    
    # Summary
    avg_reward = np.mean([r['reward'] for r in results])
    success_rate = np.mean([r['success'] for r in results])
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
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
import pandas as pd
import numpy as np

# List your reward CSV files here
files = {
    "DQN": "dqn_rewards.csv",
    "Double DQN": "double_dqn_rewards.csv",
    "DDPG": "ddpg_rewards.csv",
    "TD3": "td3_rewards.csv",
    "A2C": "a2c_rewards.csv",
    "PPO": "ppo_rewards.csv",
    "SAC": "sac_rewards.csv"
}

LAST_N = 100  # number of final episodes to average

summary = []

for algo, path in files.items():
    df = pd.read_csv(path)
    rewards = df["reward"].values

    final_avg = np.mean(rewards[-LAST_N:])
    peak = np.max(rewards)

    summary.append({
        "Algorithm": algo,
        "Final Avg Reward (last 100)": final_avg,
        "Peak Reward": peak
    })

summary_df = pd.DataFrame(summary)
print(summary_df)

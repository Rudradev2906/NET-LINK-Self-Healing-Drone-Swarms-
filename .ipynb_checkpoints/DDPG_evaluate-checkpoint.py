import gymnasium as gym
import torch
from DDPG_agent import Actor

env = gym.make("Humanoid-v5", render_mode="human")
state, _ = env.reset()

actor = Actor(...)
actor.load_state_dict(torch.load("ddpg_actor.pth"))
actor.eval()

done = False
while not done:
    action = actor(torch.FloatTensor(state).unsqueeze(0)).detach().numpy()[0]
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

env.close()

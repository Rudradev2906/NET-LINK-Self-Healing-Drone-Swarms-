import gymnasium as gym
import numpy as np

class DiscreteHumanoid(gym.Wrapper):
    """
    Wrapper that converts continuous Humanoid-v5 action space to discrete.
    Creates discrete actions: [zero, +0.5, -0.5] for each action dimension.
    """
    def __init__(self, env):
        super().__init__(env)
        self.action_list = self._build_actions()
        self.action_space = gym.spaces.Discrete(len(self.action_list))

    def _build_actions(self):
        """Build discrete action set from continuous action space."""
        actions = []
        dim = self.env.action_space.shape[0]

        # Add zero action (do nothing)
        zero = np.zeros(dim)
        actions.append(zero)

        # Add positive and negative actions for each dimension
        for i in range(dim):
            a_pos = np.zeros(dim)
            a_neg = np.zeros(dim)
            a_pos[i] = 0.5
            a_neg[i] = -0.5
            actions.append(a_pos)
            actions.append(a_neg)

        return actions

    def step(self, action):
        """Execute discrete action by mapping to continuous action."""
        if not isinstance(action, (int, np.integer)):
            raise ValueError(f"Action must be integer, got {type(action)}")
        if action < 0 or action >= len(self.action_list):
            raise ValueError(f"Action {action} out of range [0, {len(self.action_list)})")
        return self.env.step(self.action_list[action])

    def reset(self, **kwargs):
        """Reset environment."""
        return self.env.reset(**kwargs)
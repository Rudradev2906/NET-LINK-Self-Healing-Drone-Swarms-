import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

class NetLinkEnv(gym.Env):
    """
    Project NET-LINK: Self-Healing Communication Swarm (Enhanced)
    
    A custom environment where 5 drones must form a multi-hop relay chain
    between a static Base Station and a moving Rescue Team (Target).
    
    Enhancements:
    - Dense reward shaping for faster learning
    - Movement-based battery drain
    - Collision penalties
    - Better observation space with normalized features
    - Curriculum learning support
    - Comprehensive metrics tracking
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None, difficulty="medium"):
        super(NetLinkEnv, self).__init__()
        
        # --- Constants from Project Specs ---
        self.NUM_DRONES = 5
        self.AREA_SIZE = 100.0
        self.D_MAX = 20.0
        self.BASE_POS = np.array([10.0, 50.0])
        
        # Physics limits
        self.MAX_SPEED = 2.0
        self.MIN_SPACING = 2.0  # Minimum distance between drones
        
        # Battery parameters (more realistic)
        self.BATTERY_MAX = 1.0
        self.BATTERY_IDLE_DRAIN = 0.0005  # Drain per step when stationary
        self.BATTERY_MOVE_DRAIN = 0.002   # Additional drain per unit distance
        
        # Difficulty settings (curriculum learning)
        self.difficulty = difficulty
        self._set_difficulty_params()
        
        # --- Action Space ---
        # Continuous (vx, vy) for all 5 drones
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.NUM_DRONES, 2), dtype=np.float32
        )

        # --- Observation Space (Enhanced) ---
        # Per Drone: [rel_x_prev, rel_y_prev, dist_prev, rel_x_next, rel_y_next, 
        #             dist_next, battery, boundary_dist_x, boundary_dist_y, 
        #             target_vel_x, target_vel_y]
        # 11 features per drone
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.NUM_DRONES, 11), dtype=np.float32
        )

        self.render_mode = render_mode
        self.fig, self.ax = None, None
        
        # Metrics tracking
        self.episode_metrics = {
            'chain_connected_steps': 0,
            'total_distance_traveled': 0,
            'min_battery': 1.0,
            'collision_count': 0,
            'boundary_violations': 0
        }

    def _set_difficulty_params(self):
        """Set parameters based on difficulty level for curriculum learning"""
        if self.difficulty == "easy":
            self.target_speed = 0.2
            self.target_randomness = 0.1
            self.initial_target_dist = 50.0
        elif self.difficulty == "medium":
            self.target_speed = 0.5
            self.target_randomness = 0.3
            self.initial_target_dist = 70.0
        else:  # hard
            self.target_speed = 0.8
            self.target_randomness = 0.5
            self.initial_target_dist = 85.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 1. Initialize Drone Positions (linearly spaced towards target for easier start)
        self.drone_positions = np.zeros((self.NUM_DRONES, 2), dtype=np.float32)
        
        # Start with some spread rather than clustered
        for i in range(self.NUM_DRONES):
            # Position drones in a rough line from base towards target area
            x = self.BASE_POS[0] + (i + 1) * 10
            y = self.BASE_POS[1] + self.np_random.uniform(-5, 5)
            self.drone_positions[i] = [x, y]
        
        # 2. Initialize Target Position
        target_x = self.BASE_POS[0] + self.initial_target_dist
        target_y = self.BASE_POS[1] + self.np_random.uniform(-20, 20)
        self.target_pos = np.array([target_x, target_y], dtype=np.float32)
        self.target_pos = np.clip(self.target_pos, 5, self.AREA_SIZE - 5)
        
        # 3. Target velocity (for predictability)
        angle = self.np_random.uniform(0, 2 * np.pi)
        self.target_velocity = np.array([
            np.cos(angle) * self.target_speed,
            np.sin(angle) * self.target_speed
        ])
        
        # 4. Initialize Battery
        self.battery_levels = np.full(self.NUM_DRONES, self.BATTERY_MAX, dtype=np.float32)
        
        # 5. Reset tracking variables
        self.current_step = 0
        self.max_steps = 500
        self.last_positions = self.drone_positions.copy()
        
        # Reset metrics
        self.episode_metrics = {
            'chain_connected_steps': 0,
            'total_distance_traveled': 0,
            'min_battery': 1.0,
            'collision_count': 0,
            'boundary_violations': 0
        }

        return self._get_obs(), {}

    def _get_obs(self):
        """
        Enhanced observation with normalized features and additional context
        """
        obs_matrix = np.zeros((self.NUM_DRONES, 11), dtype=np.float32)
        
        for i in range(self.NUM_DRONES):
            curr_pos = self.drone_positions[i]
            
            # --- Behind (Towards Base) ---
            if i == 0:
                pos_behind = self.BASE_POS
            else:
                pos_behind = self.drone_positions[i-1]
            
            rel_behind = pos_behind - curr_pos
            dist_behind = np.linalg.norm(rel_behind) + 1e-6
            
            # --- Ahead (Towards Target) ---
            if i == self.NUM_DRONES - 1:
                pos_ahead = self.target_pos
            else:
                pos_ahead = self.drone_positions[i+1]
            
            rel_ahead = pos_ahead - curr_pos
            dist_ahead = np.linalg.norm(rel_ahead) + 1e-6
            
            # --- Boundary distances (normalized) ---
            boundary_x = min(curr_pos[0], self.AREA_SIZE - curr_pos[0]) / self.AREA_SIZE
            boundary_y = min(curr_pos[1], self.AREA_SIZE - curr_pos[1]) / self.AREA_SIZE
            
            # --- Populate observation ---
            obs_matrix[i] = [
                rel_behind[0] / self.D_MAX,  # Normalized relative positions
                rel_behind[1] / self.D_MAX,
                dist_behind / self.D_MAX,     # Distance to previous node
                rel_ahead[0] / self.D_MAX,
                rel_ahead[1] / self.D_MAX,
                dist_ahead / self.D_MAX,      # Distance to next node
                self.battery_levels[i],       # Battery level
                boundary_x,                    # Distance to x boundary
                boundary_y,                    # Distance to y boundary
                self.target_velocity[0] / self.target_speed,  # Target velocity
                self.target_velocity[1] / self.target_speed
            ]
            
        return obs_matrix

    def step(self, actions):
        self.current_step += 1
        
        # 1. Update Target Dynamics (More realistic movement)
        # Add some randomness to velocity
        random_accel = self.np_random.uniform(-self.target_randomness, 
                                              self.target_randomness, size=2)
        self.target_velocity += random_accel
        
        # Keep velocity bounded
        speed = np.linalg.norm(self.target_velocity)
        if speed > self.target_speed:
            self.target_velocity = self.target_velocity / speed * self.target_speed
        
        # Update position
        self.target_pos += self.target_velocity
        
        # Bounce off boundaries
        if self.target_pos[0] <= 5 or self.target_pos[0] >= self.AREA_SIZE - 5:
            self.target_velocity[0] *= -1
            self.target_pos[0] = np.clip(self.target_pos[0], 5, self.AREA_SIZE - 5)
        if self.target_pos[1] <= 5 or self.target_pos[1] >= self.AREA_SIZE - 5:
            self.target_velocity[1] *= -1
            self.target_pos[1] = np.clip(self.target_pos[1], 5, self.AREA_SIZE - 5)

        # 2. Apply Actions to Drones
        scaled_actions = actions * self.MAX_SPEED
        movement = scaled_actions
        self.drone_positions += movement
        
        # Clip to boundaries and track violations
        old_pos = self.drone_positions.copy()
        self.drone_positions = np.clip(self.drone_positions, 0, self.AREA_SIZE)
        boundary_hit = np.any(old_pos != self.drone_positions)
        if boundary_hit:
            self.episode_metrics['boundary_violations'] += 1
        
        # 3. Update Battery (based on movement)
        distances_moved = np.linalg.norm(movement, axis=1)
        movement_drain = self.BATTERY_MOVE_DRAIN * distances_moved
        self.battery_levels -= (self.BATTERY_IDLE_DRAIN + movement_drain)
        self.battery_levels = np.clip(self.battery_levels, 0, self.BATTERY_MAX)
        
        # Update metrics
        self.episode_metrics['total_distance_traveled'] += np.sum(distances_moved)
        self.episode_metrics['min_battery'] = min(self.episode_metrics['min_battery'], 
                                                   np.min(self.battery_levels))
        
        # 4. Calculate all link distances
        distances = []
        
        # Base -> D0
        dist_base = np.linalg.norm(self.drone_positions[0] - self.BASE_POS)
        distances.append(dist_base)
        
        # D(i) -> D(i+1)
        for i in range(self.NUM_DRONES - 1):
            dist = np.linalg.norm(self.drone_positions[i+1] - self.drone_positions[i])
            distances.append(dist)
            
        # D(last) -> Target
        dist_target = np.linalg.norm(self.target_pos - self.drone_positions[-1])
        distances.append(dist_target)
        
        # 5. Check connectivity
        chain_connected = all(d <= self.D_MAX for d in distances)
        max_link_dist = max(distances)
        
        if chain_connected:
            self.episode_metrics['chain_connected_steps'] += 1
        
        # 6. Check for collisions (drones too close)
        collision_penalty = 0
        for i in range(self.NUM_DRONES):
            for j in range(i+1, self.NUM_DRONES):
                dist = np.linalg.norm(self.drone_positions[i] - self.drone_positions[j])
                if dist < self.MIN_SPACING:
                    collision_penalty += (self.MIN_SPACING - dist)
                    self.episode_metrics['collision_count'] += 1
        
        # 7. Dense Reward Shaping
        reward = 0
        
        if chain_connected:
            # Major reward for successful connection
            reward += 10.0
            
            # Bonus for maintaining good spacing (prevents clustering)
            avg_spacing = np.mean(distances[1:-1])  # Inter-drone distances
            spacing_quality = 1.0 - abs(avg_spacing - self.D_MAX/2) / (self.D_MAX/2)
            reward += 2.0 * max(0, spacing_quality)
            
        else:
            # Progressive reward based on how close we are to connecting
            # Reward for each link that IS connected
            connected_links = sum(1 for d in distances if d <= self.D_MAX)
            reward += 1.0 * connected_links
            
            # Penalty proportional to worst link
            worst_link_penalty = -0.5 * (max_link_dist - self.D_MAX) / self.D_MAX
            reward += worst_link_penalty
            
            # Small reward for getting last drone closer to target
            target_proximity = -0.1 * (dist_target / self.D_MAX)
            reward += target_proximity
        
        # 8. Penalties
        # Collision penalty
        reward -= 1.0 * collision_penalty
        
        # Battery penalty (encourage efficiency)
        low_battery_penalty = -2.0 * np.sum(np.maximum(0, 0.2 - self.battery_levels))
        reward += low_battery_penalty
        
        # Boundary penalty
        if boundary_hit:
            reward -= 0.5
        
        # 9. Check Termination
        terminated = False
        truncated = False
        
        if self.current_step >= self.max_steps:
            truncated = True
            
        if np.any(self.battery_levels <= 0):
            terminated = True
            reward -= 20.0  # Large penalty for battery depletion
            
        # Success condition: maintain chain for extended period
        if self.episode_metrics['chain_connected_steps'] >= 100:
            reward += 50.0  # Bonus for sustained connection
        
        info = {
            'chain_connected': chain_connected,
            'max_link_distance': max_link_dist,
            'distances': distances,
            'metrics': self.episode_metrics.copy()
        }

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self.fig is None:
                plt.ion()
                self.fig, self.ax = plt.subplots(figsize=(8, 8))
            
            self.ax.clear()
            self.ax.set_xlim(-5, self.AREA_SIZE + 5)
            self.ax.set_ylim(-5, self.AREA_SIZE + 5)
            self.ax.set_aspect('equal')
            self.ax.grid(True, alpha=0.3)
            
            # Draw communication range circles
            for i in range(self.NUM_DRONES):
                circle = Circle(self.drone_positions[i], self.D_MAX, 
                               fill=False, color='blue', alpha=0.1, linestyle='--')
                self.ax.add_patch(circle)
            
            # Plot Base with communication range
            base_circle = Circle(self.BASE_POS, self.D_MAX, 
                                fill=False, color='black', alpha=0.15, linestyle='--')
            self.ax.add_patch(base_circle)
            self.ax.plot(self.BASE_POS[0], self.BASE_POS[1], 'ks', 
                        markersize=12, label="Base Station")
            
            # Plot Target with velocity arrow
            self.ax.plot(self.target_pos[0], self.target_pos[1], 'r*', 
                        markersize=15, label="Rescue Team")
            # Velocity arrow
            self.ax.arrow(self.target_pos[0], self.target_pos[1],
                         self.target_velocity[0] * 5, self.target_velocity[1] * 5,
                         head_width=2, head_length=1.5, fc='red', ec='red', alpha=0.5)
            
            # Plot Drones with battery indicators
            for i in range(self.NUM_DRONES):
                battery = self.battery_levels[i]
                color = plt.cm.RdYlGn(battery)  # Red=low, Green=high
                self.ax.plot(self.drone_positions[i, 0], self.drone_positions[i, 1], 
                           'o', color=color, markersize=10, markeredgecolor='black')
                # Battery text
                self.ax.text(self.drone_positions[i, 0], self.drone_positions[i, 1] - 3,
                           f'{battery:.0%}', fontsize=8, ha='center')
            
            # Draw Connections with color coding
            # Base -> D0
            dist = np.linalg.norm(self.drone_positions[0] - self.BASE_POS)
            color = 'green' if dist <= self.D_MAX else 'red'
            self.ax.plot([self.BASE_POS[0], self.drone_positions[0, 0]], 
                        [self.BASE_POS[1], self.drone_positions[0, 1]], 
                        color=color, linewidth=2, alpha=0.6)
            
            # Inter-drone connections
            for i in range(self.NUM_DRONES - 1):
                dist = np.linalg.norm(self.drone_positions[i+1] - self.drone_positions[i])
                color = 'green' if dist <= self.D_MAX else 'red'
                self.ax.plot([self.drone_positions[i, 0], self.drone_positions[i+1, 0]],
                           [self.drone_positions[i, 1], self.drone_positions[i+1, 1]], 
                           color=color, linewidth=2, alpha=0.6)
            
            # Last drone -> Target
            dist = np.linalg.norm(self.target_pos - self.drone_positions[-1])
            color = 'green' if dist <= self.D_MAX else 'red'
            self.ax.plot([self.drone_positions[-1, 0], self.target_pos[0]],
                        [self.drone_positions[-1, 1], self.target_pos[1]], 
                        color=color, linewidth=2, alpha=0.6)
            
            # Status text
            chain_status = "CONNECTED" if self.episode_metrics['chain_connected_steps'] > 0 else "DISCONNECTED"
            status_color = 'green' if chain_status == "CONNECTED" else 'red'
            self.ax.text(50, 95, f"Chain: {chain_status}", 
                        fontsize=12, weight='bold', ha='center', color=status_color)
            self.ax.text(50, 90, f"Step: {self.current_step}/{self.max_steps}", 
                        fontsize=10, ha='center')
            
            self.ax.legend(loc='upper right')
            self.ax.set_title("NET-LINK: Self-Healing Communication Swarm", fontsize=14, weight='bold')
            
            plt.pause(0.01)

    def close(self):
        if self.fig:
            plt.close(self.fig)
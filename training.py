import gymnasium as gym
import numpy as np
import random

# 1. Setup the Environment
# Note: rendering during training makes it slow. Remove "human" to train faster!
env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="human")

# 2. Initialize the Q-Table
state_size = env.observation_space.n
action_size = env.action_space.n
q_table = np.zeros((state_size, action_size))

# 3. Hyperparameters
learning_rate = 0.8 
gamma = 0.95        
epsilon = 1.0       
decay_rate = 0.001  
min_epsilon = 0.01  

# 4. Training Loop
num_episodes = 1000

for episode in range(num_episodes):
    state, info = env.reset()
    done = False
    
    while not done:
        # --- CHOOSE ACTION ---
        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample() 
        else:
            action = np.argmax(q_table[state]) 

        # --- TAKE ACTION ---
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # --- CUSTOM REWARD LOGIC ---
        # If position didn't change, they hit a wall.
        if next_state == state:
            current_reward = -0.1  # Penalty for bumping a wall
        else:
            current_reward = reward # Keep original (0 or 1 for goal)

        # --- THE LEARNING (Bellman Equation) ---
        best_next_action = np.max(q_table[next_state])
        
        # We use current_reward (which includes our penalty) instead of reward
        q_table[state, action] += learning_rate * (
            current_reward + gamma * best_next_action - q_table[state, action]
        )

        state = next_state

    # Decay epsilon
    epsilon = max(min_epsilon, epsilon - decay_rate)

    if (episode + 1) % 100 == 0:
        print(f"Episode {episode + 1} finished. Current Epsilon: {epsilon:.2f}")

print("\nFinal Q-Table:")
print(q_table)

# 5. Save the brain
np.save("frozen_lake_qtable.npy", q_table)
print("Model saved to frozen_lake_qtable.npy")

env.close()
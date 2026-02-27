import gymnasium as gym
import numpy as np
import time

# 1. Setup the Environment
# We use 'human' render_mode so we can actually see the window
env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="human")

# 2. Load the "Brain"
try:
    q_table = np.load("frozen_lake_qtable.npy")
    print("Brain loaded successfully!")
except FileNotFoundError:
    print("Error: Could not find the saved Q-Table. Run training.py first.")
    exit()

# 3. Play the Game
state, info = env.reset()
terminated = False
truncated = False

print("Watching the agent play...")

while not (terminated or truncated):
    # EXPLOIT ONLY: No more randomness. 
    # Just pick the best action according to the table.
    action = np.argmax(q_table[state])

    # Take the step
    state, reward, terminated, truncated, info = env.step(action)
    
    # Optional: Slow down the frame rate so it's not too fast to see
    time.sleep(0.5) 
    
    env.render()

if reward == 1:
    print("The agent reached the Goal!")
else:
    print("The agent fell into a hole.")

env.close()
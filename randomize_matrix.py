import re
import numpy as np
import random

num_states = 1
num_actions = 8
transition_function = np.array((1, num_actions, num_actions, 1), dtype=float)
reward_function = np.array((1, num_actions, num_actions), dtype=float)

# for i in range(10):
#     transition_function = np.random.uniform(0, 1, (1, num_actions, num_actions, 1))
#     transition_function = transition_function / transition_function.sum(axis=-1, keepdims=True)
#     reward_function = np.random.uniform(0, 1, (1, num_actions, num_actions))

#     np.save(f'transition_func_mat/8transition_function_{i}.npy', transition_function)
#     np.save(f'reward_func_mat/8reward_function_{i}.npy', reward_function)

i=1
transition_function = np.load(f'transition_func_mat/transition_function_{i}.npy')
reward_function = np.load(f'reward_func_mat/reward_function_{i}.npy')

print(transition_function)
print(np.linalg.det(reward_function))
#print(reward_function.size[3])

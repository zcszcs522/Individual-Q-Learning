import re
import numpy as np
import random

num_states = 5
num_actions = 8
transition_function = np.array((num_states, num_actions, num_actions, num_states), dtype=float)
reward_function = np.array((num_states, num_actions, num_actions), dtype=float)

for i in range(10):
    transition_function = np.random.uniform(0, 1, (num_states, num_actions, num_actions, num_states))
    transition_function = transition_function / transition_function.sum(axis=-1, keepdims=True)
    reward_function = np.random.uniform(0, 1, (num_states, num_actions, num_actions))

    np.save(f'transition_func_mat/8_5transition_function_{i}.npy', transition_function)
    np.save(f'reward_func_mat/8_5reward_function_{i}.npy', reward_function)

i=8
transition_function = np.load(f'transition_func_mat/8_5transition_function_{i}.npy')
reward_function = np.load(f'reward_func_mat/8_5reward_function_{i}.npy')

print(reward_function)
print(np.linalg.det(reward_function))
#print(reward_function.size[3])

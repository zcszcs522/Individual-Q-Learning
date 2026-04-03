import numpy as np
import sys
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os

# Build directory
os.makedirs("fig_nash", exist_ok=True)

# Parametera
GAMMA = 0
TAU_LIST = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]  

def compute_gradients(t, y, transition_function, reward_function, TAU, GAMMA, state):
    """
    Compute the gradients of Q1 and Q2 in a 1D tensor
    """

    #check the rank of reward_function
    reward = reward_function[0]
    det = np.linalg.det(reward)
    #if not abs(det) > 1e-6:
        #raise ValueError("Reward function is not full rank")
    
    n_states, n_actions = 1, 8
    total_size = n_states * n_actions * 2
    
    # Faltten Q1 and Q2
    Q1_flat = y[:n_states*n_actions]
    Q2_flat = y[n_states*n_actions:total_size]
    
    Q1 = Q1_flat#.reshape(n_states, n_actions)
    Q2 = Q2_flat#.reshape(n_states, n_actions)
    
    # Compute strategies from Q
    pi1 = scipy.special.softmax(Q1/TAU)#, axis=1)  # (50, 5)
    pi2 = scipy.special.softmax(Q2/TAU)#, axis=1)  # (50, 5)
    
    value1 = scipy.special.logsumexp(Q1/TAU)#, axis=1)  # (50,)
    value2 = scipy.special.logsumexp(Q2/TAU)#, axis=1)  # (50,)
    
    # Initialization of Gradient
    Q1_grad = np.zeros_like(Q1)
    Q2_grad = np.zeros_like(Q2)
    
    # Compute the gradient for all the state
    for s in range(n_states):
        # Next Q 
        # transition_function[s, a1, a2, s']  (5, 5, 50)
        avg_next_Q1 = TAU * transition_function[s, :, :, s]*value1.item()#, axes=([2], [0]))  # (5,5)
        avg_next_Q2 = TAU * transition_function[s, :, :, s]*value2.item()#, axes=([2], [0]))  # (5,5)
        
        # H Function
        H1 = reward_function[s, :, :] + GAMMA * avg_next_Q1  # (5,5)
        H2 = -reward_function[s, :, :] + GAMMA * avg_next_Q2  # (5,5)
        
        # Gradient
        Q1_grad = np.dot(H1, pi2) - Q1  # H1, Pi2
        Q2_grad = np.dot(pi1, H2) - Q2  # H2, Pi1
        Q1_grad = np.divide(Q1_grad, pi1, out=np.zeros_like(Q1_grad), where=(pi1 > 0))
        Q2_grad = np.divide(Q2_grad, pi2, out=np.zeros_like(Q2_grad), where=(pi2 > 0))
    
    # Flatten Gradient
    grad_flat = np.concatenate([Q1_grad.flatten(), Q2_grad.flatten()])
    
    return grad_flat

def step(y, state1, action1, state2, action2, step, transition_function, reward_function, TAU, GAMMA):
    grad = compute_gradients(0, y, transition_function, reward_function, TAU, GAMMA, 0)
    
    n_states, n_actions = 1, 8
    total_size = n_states * n_actions * 2
    
    # Faltten Q1 and Q2
    Q1_flat = y[:n_states*n_actions]
    Q2_flat = y[n_states*n_actions:total_size]
    grad1_flat = grad[:n_states*n_actions]
    grad2_flat = grad[n_states*n_actions:total_size]
    pos1 = state1 * n_actions + action1
    pos2 = state2 * n_actions + action2 

    Q1_flat[pos1] += 1/step * grad1_flat[pos1]
    Q2_flat[pos2] += 1/step * grad2_flat[pos2]
    #print(len(grad1_flat[pos1]/step), len(grad2_flat[pos2]/step))
    norm = np.linalg.norm(grad1_flat[pos1]/step) + np.linalg.norm(grad2_flat[pos2]/step)

    y = np.concatenate([Q1_flat, Q2_flat])
    pi1 = scipy.special.softmax(Q1_flat/TAU)
    pi2 = scipy.special.softmax(Q2_flat/TAU)

    return y, pi1, pi2, norm

def compute_norm(t, y, transition_function, reward_function, TAU, GAMMA):
    
    # n_states, n_actions = 1, 8
    # total_size = n_states * n_actions * 2
    
    # Q1_flat = y[:n_states*n_actions]
    # Q2_flat = y[n_states*n_actions:total_size]
    
    # Q1 = Q1_flat.reshape(n_states, n_actions)
    # Q2 = Q2_flat.reshape(n_states, n_actions)
    
    # pi1 = scipy.special.softmax(Q1/TAU, axis=1)
    # pi2 = scipy.special.softmax(Q2/TAU, axis=1)
    
    # value1 = scipy.special.logsumexp(Q1/TAU, axis=1)
    # value2 = scipy.special.logsumexp(Q2/TAU, axis=1)
    
    # total_norm = 0
    
    # for s in range(n_states):
         
    #     avg_next_Q1 = TAU * np.tensordot(transition_function[s, :, :, :], value1, axes=([2], [0]))
    #     avg_next_Q2 = TAU * np.tensordot(transition_function[s, :, :, :], value2, axes=([2], [0]))
        
    #     H1 = reward_function[s, :, :] + GAMMA * avg_next_Q1
    #     H2 = -reward_function[s, :, :] + GAMMA * avg_next_Q2
        
    #     Q1_grad = np.dot(H2, pi2[s, :]) - Q1[s, :]
    #     Q2_grad = np.tensordot(pi1[s, :], H1, axes=([0], [0])) - Q2[s, :]
    reward = reward_function[0]
    det = np.linalg.det(reward)
    #if not abs(det) > 1e-6:
        #raise ValueError("Reward function is not full rank")
    
    n_states, n_actions = 1, 8
    total_size = n_states * n_actions * 2
    
    # Faltten Q1 and Q2
    Q1_flat = y[:n_states*n_actions]
    Q2_flat = y[n_states*n_actions:total_size]
    
    Q1 = Q1_flat#.reshape(n_states, n_actions)
    Q2 = Q2_flat#.reshape(n_states, n_actions)
    
    # Compute strategies from Q
    pi1 = scipy.special.softmax(Q1/TAU)#, axis=1)  # (50, 5)
    pi2 = scipy.special.softmax(Q2/TAU)#, axis=1)  # (50, 5)
    
    value1 = scipy.special.logsumexp(Q1/TAU)#, axis=1)  # (50,)
    value2 = scipy.special.logsumexp(Q2/TAU)#, axis=1)  # (50,)
    
    # Initialization of Gradient
    Q1_grad = np.zeros_like(Q1)
    Q2_grad = np.zeros_like(Q2)
    
    # Compute the gradient for all the state
    total_norm = 0
    for s in range(n_states):
        # Next Q 
        # transition_function[s, a1, a2, s']  (5, 5, 50)
        avg_next_Q1 = TAU * transition_function[s, :, :, s]*value1.item()#, axes=([2], [0]))  # (5,5)
        avg_next_Q2 = TAU * transition_function[s, :, :, s]*value2.item()#, axes=([2], [0]))  # (5,5)
        
        # H Function
        H1 = reward_function[s, :, :] + GAMMA * avg_next_Q1  # (5,5)
        H2 = -reward_function[s, :, :] + GAMMA * avg_next_Q2  # (5,5)
        
        # Gradient
        Q1_grad = np.dot(H1, pi2) - Q1  # H1， Pi2
        Q2_grad = np.dot(pi1, H2) - Q2  # H2， Pi1  
        #Q1_grad = Q1_grad / pi1 / (t+1)
        #Q2_grad = Q2_grad / pi2 / (t+1)
        print(len(Q1_grad), len(Q2_grad))
        total_norm += np.linalg.norm(Q1_grad, ord=1) + np.linalg.norm(Q2_grad, ord=1)
    
    return total_norm

def safe_entropy_vectorized_mask(probs):
    """Safely compute entropy using a mask to avoid log(0)"""
    # probs can be multi-dimensional arrays
    mask = probs > 0
    # Use einsum or sum to compute weighted log
    # Multiply probs and log(probs), but only for non-zero elements
    log_probs = np.zeros_like(probs)
    log_probs[mask] = np.log(probs[mask])
    return -np.sum(probs * log_probs, axis=-1)

def compute_nash_gap(t, y, transition_function, reward_function, TAU, GAMMA):
    
    n_states, n_actions = 1, 8
    total_size = n_states * n_actions * 2
    
    Q1_flat = np.array(y[:n_states*n_actions])
    Q2_flat = np.array(y[n_states*n_actions:total_size])
    
    # Q1 = Q1_flat.reshape(n_states, n_actions)
    # Q2 = Q2_flat.reshape(n_states, n_actions)
    
    # pi1 = scipy.special.softmax(Q1/TAU, axis=1)
    # pi2 = scipy.special.softmax(Q2/TAU, axis=1)
    # pi1 = pi1[0]
    # pi2 = pi2[0]
    reward_inverse = np.linalg.inv(reward_function[0])
    pi1 = scipy.special.softmax(Q1_flat/TAU)
    pi2 = scipy.special.softmax(Q2_flat/TAU)
    #pi1 = -np.dot(Q2_flat, reward_inverse) #此处R2为-R1^T
    #pi2 = np.dot(reward_inverse, Q1_flat)
    #print(pi1.shape)
    #print(pi2.shape)
    
    # Q1_flat is just Q1_new, similarly for Q2
    Q1_new = np.einsum('sab,b->sa', reward_function, pi2)
    Q2_new = np.einsum('sab,a->sb', -reward_function, pi1)
    
    # This time use the real policy
    pi1_opt = scipy.special.softmax(Q1_new/TAU, axis=1)
    pi2_opt = scipy.special.softmax(Q2_new/TAU, axis=1)
    pi1_opt = pi1_opt[0]
    pi2_opt = pi2_opt[0]

    value1 = TAU * scipy.special.logsumexp(Q1_new/TAU, axis=1)
    value2 = TAU * scipy.special.logsumexp(Q2_new/TAU, axis=1)
    # value1 = np.sum(pi1_opt * Q1_new, axis=1) - TAU * np.sum(pi1_opt * np.log(pi1_opt))#TAU * scipy.special.logsumexp(Q1_new/TAU, axis=1)  # 形状: (n_states,)
    # value2 = np.sum(pi2_opt * Q2_new, axis=1) - TAU * np.sum(pi2_opt * np.log(pi2_opt))#TAU * scipy.special.logsumexp(Q2_new/TAU, axis=1)  # 形状: (n_states,)
    
    entropy1 = safe_entropy_vectorized_mask(pi1)
    entropy2 = safe_entropy_vectorized_mask(pi2)
    # V1(s) = Σ_a1 π1(s,a1) * Q1(s,a1) - τ * H(π1)
    current_val1 = np.sum(pi1 * Q1_new, axis=1) + TAU * entropy1
    current_val2 = np.sum(pi2 * Q2_new, axis=1) + TAU * entropy2
    
    # Nash Gap
    gap1 = value1 - current_val1  # shape: (n_states,)
    gap2 = value2 - current_val2  # shape: (n_states,)

    return (gap1 + gap2)[0]  # return scalar value

def compute_distance(t, y, transition_function, reward_function, TAU, GAMMA):
    n_states, n_actions = 1, 8
    total_size = n_states * n_actions * 2
    
    Q1_flat = np.array(y[:n_states*n_actions])
    Q2_flat = np.array(y[n_states*n_actions:total_size])
    # Q1_flat is just Q1_new, similarly for Q2
    Q1_new = Q1_flat.reshape(n_states, n_actions)
    Q2_new = Q2_flat.reshape(n_states, n_actions)
    
    # This time use the real policy
    pi1_opt = (scipy.special.softmax(Q1_new/TAU, axis=1))[0]
    pi2_opt = (scipy.special.softmax(Q2_new/TAU, axis=1))[0]
    
    avg_pi = np.array([1/3, 1/3, 1/3])

    distance = np.linalg.norm(pi1_opt - avg_pi) + np.linalg.norm(pi2_opt - avg_pi)
    return distance


for i in range(1, 7):
    
    transition_function = np.load(f"transition_func_mat/8transition_function_{i}.npy")
    reward_function = np.load(f"reward_func_mat/8reward_function_{i}.npy")
    #transition_function = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.0, 0.1, 0.9]])
    transition_function = transition_function.reshape(1, 8, 8, 1)
    #reward_function = -np.array([[[0, -1, 1], [1, 0, -1], [-1, 1, 0]]])
    
    for TAU in TAU_LIST:
        print(f"Processing tau={TAU}, initialization {i}")
        
        lr = 0.005  

        n_states, n_actions, steps = 1, 8, 200
        pi1_initial = np.random.uniform(0,1, (n_actions))
        pi1_initial = pi1_initial / np.sum(pi1_initial)
        pi2_initial = np.random.uniform(0,1, (n_actions))
        pi2_initial = pi2_initial / np.sum(pi2_initial)
        Q1_initial = np.dot(reward_function[0], pi2_initial)
        Q1_initial = Q1_initial.reshape(n_states, n_actions)
        Q2_initial = -np.dot(reward_function[0], pi1_initial)
        Q2_initial = Q2_initial.reshape(n_states, n_actions)
        
        y0 = np.concatenate([Q1_initial.flatten(), Q2_initial.flatten()])
        y = y0
        pi1 = pi1_initial
        pi2 = pi2_initial

        # t_span = (0, steps)  # Extended time span to observe convergence
        # t_eval = np.linspace(0, steps, 500)  # Reduced density but longer time span  
        
        solu_t = [j for j in range(1000000)]  # removed one zero
        solu_y = []
        solu_norm = []
        solu_pi1 = np.zeros((1000000, n_actions))
        solu_pi2 = np.zeros((1000000, n_actions))
        for t in solu_t:
            state1, state2 = 0, 0
            epsilon = 0.1
            if np.random.rand() < epsilon:
                action1 = np.random.choice(len(pi1))
                action2 = np.random.choice(len(pi2))
            else:
                # action1 = np.argmax(pi1)
                # action2 = np.argmax(pi2)
                action1 = np.random.choice(len(pi1), p=pi1)
                action2 = np.random.choice(len(pi2), p=pi2)
            y, pi1, pi2, norm = step(y, state1, action1, state2, action2, t+1,\
                transition_function, reward_function, TAU, GAMMA)
            solu_y.append(y)
            solu_norm.append(norm)
            solu_pi1[t, :] = pi1
            solu_pi2[t, :] = pi2

        #ode_func = lambda t, y: compute_gradients(t, y, transition_function, reward_function, TAU, GAMMA, None)
        

        for _ in range(1):
        #   #for method in methods_to_try:
        #     solution = solve_ivp(
        #         ode_func, 
        #         t_span, 
        #         y0, 
        #         t_eval=t_eval,
        #         method=method[0],# Runge-Kutta for smooth system
        #         rtol=1e-6,
        #         atol=1e-8
        #     )
            
            norms = [compute_norm(t, y, transition_function, reward_function, TAU, GAMMA) 
                    for t, y in zip(solu_t, solu_y)]
            
            plt.figure(figsize=(12, 8))
            plt.plot(solu_t, norms, 'b-', linewidth=2, label='Gradient Norm')
            plt.axhline(y=1e-4, color='r', linestyle='--', 
                       label=f'Convergence Threshold (1e-4)')
            
            plt.title(f"Continuous Gradient Norm Evolution (τ={TAU}, Init={i})", fontsize=14)
            plt.xlabel("Time", fontsize=12)
            plt.ylabel("Sum of Gradient Norms", fontsize=12)
            plt.yscale('log')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(f"img_iql8/norm/{lr}_{i}_{TAU}_norm_epsilon_{epsilon}.png", dpi=300, bbox_inches='tight')
            plt.close()

#             gaps = [compute_nash_gap(t, y, transition_function, reward_function, TAU, GAMMA) 
#                     for t, y in zip(solu_t, solu_y)]

#             cnt = 0
#             for j in range(len(gaps)-1):
#                 if gaps[j] < gaps[j+1]:
#                     with open("nash_gap_check_new.txt", "a") as f:
#                         print("Gaps", gaps[j], gaps[j+1], len(gaps), file=f)
#                     cnt += 1
#             with open("nash_gap_check_new.txt", "a") as f:
#                 print(f"{i} {TAU} Nash gap violate decreasing trend {cnt} times", file=f)
            
#             plt.figure(figsize=(12, 8))
#             plt.plot(solu_t, gaps, 'b-', linewidth=2, label='Nash Gap')
#             plt.axhline(y=0, color='r', linestyle='--', 
#                        label=f'Convergence Threshold (0)')
            
#             # 确保y轴包含所有数据并留出边距
#             print(TAU, i, "gap min =", min(gaps), "max =", max(gaps))
#             plt.ylim([min(gaps) * 1.1 if min(gaps) < 0 else min(gaps) * 0.9,
#                 max(gaps) * 1.1 if max(gaps) > 0 else max(gaps) * 0.9])
#             # 如果范围太小，设置最小范围
#             if max(gaps) - min(gaps) < 1e-6:
#                 center = (max(gaps) + min(gaps)) / 2
#                 plt.ylim([center - 1e-5, center + 1e-5])
            
#             plt.ticklabel_format(style='plain', axis='x')  # 关闭 x 轴科学计数和 offset
# # 或者：
# # ax = plt.gca()
# # ax.get_xaxis().get_major_formatter().set_useOffset(False)

#             plt.title(f"Regularized Nash Gap Evolution (τ={TAU}, Init={i})", fontsize=14)
#             plt.xlabel("Time", fontsize=12)
#             plt.ylabel("Sum of Two Gaps", fontsize=12)
#             #plt.yscale('log')
#             plt.grid(True, alpha=0.3)
#             plt.legend()
            
#             plt.tight_layout()
#             plt.savefig(f"img_iql8/update_{lr}_{i}_{TAU}_gap.png", dpi=300, bbox_inches='tight')
#             plt.close()
            
#             print(f"Saved continuous figure for tau={TAU}, initialization {i}")
#             print(f"Final gap: {gaps[-1]:.6f}")
            
#         # except Exception as e:
#         #     print(f"Error solving ODE for tau={TAU}: {e}")
#         #     print("Falling back to discrete method...")

        #     
        T, N = solu_pi1.shape

        # Fix dimensions, subplots already includes figure creation
        fig, axs = plt.subplots(N, 1, figsize=(12, 8 * N), sharex=True)

        # If N=1, axs is not an array, needs handling
        if N == 1:
            axs = [axs]

        for j in range(N):
            axs[j].plot(solu_pi1[:, j])
            axs[j].set_title(f"Curve {j}")

        plt.tight_layout()  # prevent title overlap
        plt.savefig(f"img_iql8/traj/not_max_pi1_{i}_{TAU}_subplots_{epsilon}.png", dpi=300, bbox_inches='tight')
        plt.close()

        T, N = solu_pi2.shape
        fig, axs = plt.subplots(N, 1, figsize=(12, 8 * N), sharex=True)
        if N == 1:
            axs = [axs]
        for j in range(N):
            axs[j].plot(solu_pi2[:, j])
            axs[j].set_title(f"Curve {j}")
        plt.tight_layout()
        plt.savefig(f"img_iql8/traj/not_max_pi2_{i}_{TAU}_subplots.png", dpi=300, bbox_inches='tight')
        plt.close()
            
            # T, N = solu_pi2.shape

            # plt.figure(figsize=(120, 80))
            # fig, axs = plt.subplots(N, 1, sharex=True)

            # for i in range(N):
            #     axs[i].plot(solu_pi2[:, i])
            #     axs[i].set_title(f"curve {i}")

            # plt.savefig(f"img_iql8/traj/pi2_{TAU}.png", dpi=300, bbox_inches='tight')
            # plt.close()
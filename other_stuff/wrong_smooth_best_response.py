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
TAU_LIST = [0.01, 0.02, 0.05, 0.2, 0.5, 0.75, 1.0, 1.5, 2.0,\
    3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] #0.1, #0.01, 0.02, 0.05, 0.2, 0.5, 0.75, 1.0, 1.5, 2.0,
LEARNING_RATE = 0.1  # Step size for Q-value updates (set to 1.0 for standard smooth best response without smoothing) 

def compute_gradients(t, Q1, Q2, transition_function, reward_function, TAU, GAMMA, state):
    """
    Compute the gradients of Q1 and Q2 in a 1D tensor
    """

    #check the rank of reward_function
    reward = reward_function[0]
    det = np.linalg.det(reward)
    #if not abs(det) > 1e-6:
        #raise ValueError("Reward function is not full rank")
    
    n_states, n_actions = 1, 3
    total_size = n_states * n_actions * 2
    
    # # Faltten Q1 and Q2
    # Q1_flat = y[:n_states*n_actions]
    # Q2_flat = y[n_states*n_actions:total_size]
    
    # Q1 = Q1_flat.reshape(n_states, n_actions)
    # Q2 = Q2_flat.reshape(n_states, n_actions)
    
    # Compute strategies from Q
    pi1 = scipy.special.softmax(Q1/TAU, axis=1)  
    pi2 = scipy.special.softmax(Q2/TAU, axis=1)  
    
    Next_Q1 = np.einsum('sab,sb->sa', reward_function, pi2)
    Next_Q2 = np.einsum('sab,sa->sb', -reward_function, pi1)
    
    
    return pi1, pi2, Next_Q1, Next_Q2

import scipy.special

def safe_entropy(probs, axis=-1):
    """使用 logsumexp 技巧或掩码计算熵，防止 log(0)"""
    return -np.sum(probs * np.log(probs + 1e-12), axis=axis)

def compute_nash_gap_regularized(t, Q1, Q2, reward_function, TAU):
    # 假设 y 是扁平化的 Q1 和 Q2，形状为 (6,)
    n_states = 1
    n_actions = 3
    
    # Q1 = y[:n_actions].reshape(n_states, n_actions)
    # Q2 = y[n_actions:].reshape(n_states, n_actions)
    
    # 1. 根据当前的 Q 值，计算当前的策略 (正则化下的标准映射)
    # 这里的 pi 就是当前智能体实际采取的混合策略
    pi1 = scipy.special.softmax(Q1 / TAU, axis=1)
    pi2 = scipy.special.softmax(Q2 / TAU, axis=1)
    
    # 2. 计算当前策略下的期望回报 (注意：零和博弈中 Q1_expected = A @ pi2)
    # A 的形状是 (1, 3, 3), pi2 形状是 (1, 3)
    # 得到当前对手策略下，我方各动作的期望收益
    A = reward_function[0] 
    current_Q1_from_pi2 = np.dot(pi2, A.T) # (1, 3)
    current_Q2_from_pi1 = np.dot(pi1, -A)  # (1, 3)
    
    # 3. 计算“最优响应”的价值 (Soft-max Value)
    # 这是正则化博弈的精髓：最优响应的价值就是 tau * logsumexp(Q/tau)
    v_star1 = TAU * scipy.special.logsumexp(current_Q1_from_pi2 / TAU, axis=1)
    v_star2 = TAU * scipy.special.logsumexp(current_Q2_from_pi1 / TAU, axis=1)
    
    # 4. 计算“当前策略”的价值
    # V(pi) = E[Q] + tau * H(pi)
    v_curr1 = np.sum(pi1 * current_Q1_from_pi2, axis=1) + TAU * safe_entropy(pi1)
    v_curr2 = np.sum(pi2 * current_Q2_from_pi1, axis=1) + TAU * safe_entropy(pi2)
    
    # 5. Nash Gap = 最优价值 - 当前价值
    gap1 = v_star1 - v_curr1
    gap2 = v_star2 - v_curr2
    
    # 返回总 Gap (scalar)
    return max(0, (gap1 + gap2)[0])

def safe_entropy_vectorized_mask(probs):
    """安全计算熵，使用掩码避免log(0)"""
    # probs可以是多维数组
    mask = probs > 0
    # 使用einsum或sum计算加权的log
    # 我们将probs和log(probs)相乘，但只对非零元素
    log_probs = np.zeros_like(probs)
    log_probs[mask] = np.log(probs[mask])
    return -np.sum(probs * log_probs, axis=-1)

def compute_nash_gap(t, y, transition_function, reward_function, TAU, GAMMA):
    
    n_states, n_actions = 1, 3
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
    pi1 = -np.dot(reward_inverse, Q2_flat)
    pi2 = np.dot(reward_inverse, Q1_flat)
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
    gap1 = value1 - current_val1  # 形状: (n_states,)
    gap2 = value2 - current_val2  # 形状: (n_states,)
    
    return (gap1 + gap2)[0]  # 返回标量值

def compute_regularized_nash_equilibrium(reward_function, TAU, max_iter=1000, tol=1e-10):
    """
    Compute regularized Nash equilibrium using fixed point iteration.
    For regularized game: Q1* = R * pi2*, pi2* = softmax(Q2*/TAU)
                         Q2* = -R^T * pi1*, pi1* = softmax(Q1*/TAU)
    """
    n_states, n_actions = 1, 3
    R = reward_function[0]  # Shape: (3, 3)
    
    # Initialize with uniform policies
    pi1 = np.ones((n_actions,)) / n_actions
    pi2 = np.ones((n_actions,)) / n_actions
    
    for _ in range(max_iter):
        # Compute Q-values from current policies
        Q1_new = np.dot(R, pi2)
        Q2_new = -np.dot(R.T, pi1)
        
        # Compute new policies from Q-values
        pi1_new = scipy.special.softmax(Q1_new / TAU)
        pi2_new = scipy.special.softmax(Q2_new / TAU)
        
        # Check convergence
        if np.linalg.norm(pi1_new - pi1) < tol and np.linalg.norm(pi2_new - pi2) < tol:
            break
        
        pi1 = pi1_new
        pi2 = pi2_new
    
    return pi1, pi2

def compute_distance(t, pi1, pi2, Q1, Q2, pi1_opt, pi2_opt, TAU, GAMMA):
    """
    Compute distance between current policies and regularized Nash equilibrium policies.
    """
    
    # # This time use the real policy
    # pi1_opt = (scipy.special.softmax(Q1_new/TAU, axis=1))[0]
    # pi2_opt = (scipy.special.softmax(Q2_new/TAU, axis=1))[0]
    
    # Current policies (ensure correct shape)
    pi1_current = pi1[0] if pi1.ndim > 1 else pi1
    pi2_current = pi2[0] if pi2.ndim > 1 else pi2

    distance = np.linalg.norm(pi1_current - pi1_opt) + np.linalg.norm(pi2_current - pi2_opt)
    return distance

import numpy as np
from scipy.optimize import linprog

def solve_game(payoff_matrix):
    # 1. 预处理：确保矩阵全是正数（不影响均衡策略，但方便处理 V）
    offset = np.abs(np.min(payoff_matrix)) + 1
    A = payoff_matrix + offset
    
    num_rows, num_cols = A.shape

    # 2. 构建行玩家的 LP 问题 (Maximize V)
    # 实际上转化为：Minimize 1/V = sum(x_i), 其中 x_i = p_i/V
    c = np.ones(num_rows)
    # 约束：A.T * x >= 1  ->  -A.T * x <= -1
    A_ub = -A.T
    b_ub = -np.ones(num_cols)

    # 求解
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method='highs')

    if res.success:
        # 3. 提取玩家 1 (行) 的策略
        p = res.x / np.sum(res.x)
        
        # 4. 提取玩家 2 (列) 的策略
        # 在 scipy 的 highs 求解器中，对偶解（影子价格）存储在 res.ineqlin.marginals 中
        # 注意：由于是对偶关系，这些值也需要归一化
        q_raw = np.abs(res.ineqlin.marginals)
        q = q_raw / np.sum(q_raw)
        
        # 5. 计算游戏值 V (扣除 offset)
        v = (1 / res.fun) - offset
        
        return p, q, v
    else:
        return None, None, None


for i in range(6, 10):
    
    transition_function = np.load(f"transition_func_mat/transition_function_{i}.npy")
    reward_function = np.load(f"reward_func_mat/reward_function_{i}.npy")
    transition_function = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.0, 0.1, 0.9]])
    transition_function = transition_function.reshape(1, 3, 3, 1)
    #reward_function = -np.array([[[0, -1, 1], [1, 0, -1], [-1, 1, 0]]])
    pi1_opt, pi2_opt, game_value = solve_game(reward_function[0])
    print("Hao",pi1_opt, pi2_opt, game_value)
    
    for TAU in TAU_LIST:
        print(f"Processing tau={TAU}, initialization {i}")
        
        n_states, n_actions = 1, 3
        pi1_initial = np.random.uniform(0,1, (n_actions))
        pi1_initial = pi1_initial / np.sum(pi1_initial)
        pi2_initial = np.random.uniform(0,1, (n_actions))
        pi2_initial = pi2_initial / np.sum(pi2_initial)
        Q1_initial = np.dot(reward_function[0], pi2_initial)
        Q1 = Q1_initial.reshape(n_states, n_actions)
        Q2_initial = -np.dot(pi1_initial, reward_function[0])
        Q2 = Q2_initial.reshape(n_states, n_actions)
        
        y0 = np.concatenate([Q1_initial.flatten(), Q2_initial.flatten()])
        
        t_span = (0, 2000)  # Extended time span to observe convergence
        t_eval = np.linspace(0, 2000, 10000)  # Reduced density but longer time span  
        
        # ode_func = lambda t, y: compute_gradients(t, y, transition_function, reward_function, TAU, GAMMA, None)
        
        # methods_to_try = [
        #         ('LSODA', {}),     
        #         ('Radau', {}),     
        #         ('BDF', {}),         
        #         ('RK45', {}),  
        #     ]
        pi1 = pi1_initial.reshape(1, -1)
        pi2 = pi2_initial.reshape(1, -1)
        gaps = []
        TIME = []
        for t in range(10000):
        #   for method in methods_to_try:
            # solution = solve_ivp(
            #     ode_func, 
            #     t_span, 
            #     y0, 
            #     t_eval=t_eval,
            #     method=method[0],# Runge-Kutta for smooth system
            #     rtol=1e-6,
            #     atol=1e-8
            # )
            
            # norms = [compute_norm(t, y, transition_function, reward_function, TAU, GAMMA) 
            #         for t, y in zip(solution.t, solution.y.T)]
            
            # plt.figure(figsize=(12, 8))
            # plt.plot(solution.t, norms, 'b-', linewidth=2, label='Gradient Norm')
            # plt.axhline(y=1e-4, color='r', linestyle='--', 
            #            label=f'Convergence Threshold (1e-4)')
            
            # plt.title(f"Continuous Gradient Norm Evolution (τ={TAU}, Init={i}, solving_method={method})", fontsize=14)
            # plt.xlabel("Time", fontsize=12)
            # plt.ylabel("Sum of Gradient Norms", fontsize=12)
            # plt.yscale('log')
            # plt.grid(True, alpha=0.3)
            # plt.legend()
            
            # plt.tight_layout()
            # plt.savefig(f"fig_nash_check/norm_10/RRevise_{i}_{TAU}_{method}_norm.png", dpi=300, bbox_inches='tight')
            # plt.close()
            # Compute Nash Equilibrium
            # pi1_opt, pi2_opt = compute_regularized_nash_equilibrium(reward_function, TAU)
            # gap = compute_distance(t, pi1, pi2, Q1, Q2, pi1_opt, pi2_opt, TAU, GAMMA) 
            gap = compute_nash_gap_regularized(t, Q1, Q2, reward_function, TAU)
            gaps.append(gap)
            TIME.append(t)
            
            # Smooth best response update:
            # For smooth best response (quantal response), the update is:
            # Q1_{t+1} = R * π2_t (expected reward under opponent's current policy)
            # Q2_{t+1} = -R^T * π1_t
            # π1_{t+1} = softmax(Q1_{t+1}/τ)
            # π2_{t+1} = softmax(Q2_{t+1}/τ)
            
            # Compute current policies from Q-values
            pi1_current = scipy.special.softmax(Q1/TAU, axis=1)
            pi2_current = scipy.special.softmax(Q2/TAU, axis=1)
            
            # Update Q-values: Q = expected reward under opponent's policy
            Q1_next = np.einsum('sab,sb->sa', reward_function, pi2_current)
            Q2_next = np.einsum('sab,sa->sb', -reward_function, pi1_current)
            
            # Use learning rate for smooth convergence (alternative: direct update Q = Q_next)
            Q1 = Q1 + LEARNING_RATE * (Q1_next - Q1)
            Q2 = Q2 + LEARNING_RATE * (Q2_next - Q2)
            
            # Update policies based on new Q-values
            pi1 = scipy.special.softmax(Q1/TAU, axis=1)
            pi2 = scipy.special.softmax(Q2/TAU, axis=1)
            # cnt = 0
            # for j in range(len(gaps)-1):
            #     if gaps[j] < gaps[j+1]:
            #         with open("nash_gap_check_new.txt", "a") as f:
            #             print("Gaps", gaps[j], gaps[j+1], len(gaps), file=f)
            #         cnt += 1
            # with open("nash_gap_check_new.txt", "a") as f:
            #     print(f"{method[0]} {i} {TAU} Nash gap violate decreasing trend {cnt} times", file=f)
            
        plt.figure(figsize=(12, 8))
        plt.plot(TIME, gaps, 'b-', linewidth=2, label='Nash Gap')
        plt.axhline(y=0, color='r', linestyle='--', 
                       label=f'Convergence Threshold (0)')
            
        # 确保y轴包含所有数据并留出边距
        print(TAU, i, "gap min =", min(gaps), "max =", max(gaps))
        plt.ylim([min(gaps) * 1.1 if min(gaps) < 0 else min(gaps) * 0.9,
                max(gaps) * 1.1 if max(gaps) > 0 else max(gaps) * 0.9])
        # 如果范围太小，设置最小范围
        if max(gaps) - min(gaps) < 1e-6:
            center = (max(gaps) + min(gaps)) / 2
            plt.ylim([center - 1e-5, center + 1e-5])
            
        plt.ticklabel_format(style='plain', axis='x')  # 关闭 x 轴科学计数和 offset
# 或者：
# ax = plt.gca()
# ax.get_xaxis().get_major_formatter().set_useOffset(False)

        plt.title(f"Regularized Nash Gap Evolution (τ={TAU}, Init={i})")#, solving_method={method})", fontsize=14)
        plt.xlabel("Time", fontsize=12)
        plt.ylabel("Sum of Two Gaps", fontsize=12)
            #plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.legend()
            
        plt.tight_layout()
        plt.savefig(f"img/RRevise_{i}_{TAU}_gap.png", dpi=300, bbox_inches='tight')
        plt.close()
            
        print(f"Saved continuous figure for tau={TAU}, initialization {i}")
        print(f"Final gap: {gaps[-1]:.6f}")
            
        # except Exception as e:
        #     print(f"Error solving ODE for tau={TAU}: {e}")
        #     print("Falling back to discrete method...")
            
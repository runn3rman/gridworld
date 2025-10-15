# Value and policy iteration for gridworld problems
import math
import numpy as np

# Grid setup - None means wall
G = [
    [   0,   0,   0,   0,   0,  -5],
    [  25, None, None, None, 100,   0],
    [   0,  50,   0, None,   0,   0],
    [   0,  -1,   0,   0,   0,   0],
]
H, W = len(G), len(G[0])
WALK = [[(G[r][c] is not None) for c in range(W)] for r in range(H)]

# Actions: up, right, down, left
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0,-1)]
# Movement is noisy - sometimes we go in a different direction
INTENDED_P = 0.5
CW_P = 0.25
CCW_P = 0.25

def in_bounds(r, c):
    return 0 <= r < H and 0 <= c < W

def step_or_stay(r, c, dr, dc):
    """Try to move, stay if hit wall or go off grid"""
    nr, nc = r + dr, c + dc
    if not in_bounds(nr, nc) or not WALK[nr][nc]:
        return r, c
    return nr, nc

def transition_outcomes(r, c, a_idx):
    """Get possible next states and their probabilities"""
    cw = (a_idx + 1) % 4
    ccw = (a_idx - 1) % 4
    outcomes = []
    for p, idx in [(INTENDED_P, a_idx), (CW_P, cw), (CCW_P, ccw)]:
        dr, dc = ACTIONS[idx]
        nr, nc = step_or_stay(r, c, dr, dc)
        outcomes.append((p, nr, nc))
    return outcomes

STATES = [(r, c) for r in range(H) for c in range(W) if WALK[r][c]]

def zeros_V():
    """Start with immediate rewards"""
    V = np.zeros((H, W), dtype=np.float64)
    for r, c in STATES:
        V[r, c] = G[r][c]
    return V

ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}

def format_policy(Pi):
    lines = []
    for r in range(H):
        row = []
        for c in range(W):
            if not WALK[r][c]:
                row.append("█")
            else:
                a = Pi[r][c]
                row.append(ARROWS[a] if a is not None else ".")
        lines.append(" ".join(row))
    return "\n".join(lines)

def format_values(V):
    lines = []
    for r in range(H):
        row = []
        for c in range(W):
            if not WALK[r][c]:
                row.append("   █    ")
            else:
                row.append(f"{V[r,c]:7.2f}")
        lines.append(" ".join(row))
    return "\n".join(lines)

def q_value_from_V(V, r, c, gamma, a_idx):
    """Calculate Q-value for state-action pair"""
    exp_v = 0.0
    for p, nr, nc in transition_outcomes(r, c, a_idx):
        exp_v += p * V[nr, nc]
    return G[r][c] + gamma * exp_v

def greedy_policy_from_V(V, gamma):
    """Find best action for each state"""
    Pi = [[None for _ in range(W)] for _ in range(H)]
    Qmax = np.full((H, W), -np.inf, dtype=np.float64)
    for r, c in STATES:
        best_q, best_a = -np.inf, None
        for a in range(4):
            q = q_value_from_V(V, r, c, gamma, a)
            if q > best_q:
                best_q, best_a = q, a
        Pi[r][c] = best_a
        Qmax[r, c] = best_q
    return Pi, Qmax

def value_iteration(eps=1e-6, gamma=0.9, max_iters=10_000):
    """Run value iteration until convergence"""
    V = zeros_V()
    for it in range(max_iters):
        delta = 0.0
        V_new = V.copy()
        for r, c in STATES:
            best_q = -np.inf
            for a in range(4):
                best_q = max(best_q, q_value_from_V(V, r, c, gamma, a))
            delta = max(delta, abs(best_q - V[r, c]))
            V_new[r, c] = best_q
        V = V_new
        if delta < eps:
            break
    Pi, _ = greedy_policy_from_V(V, gamma)
    return V, Pi

def policy_evaluation(Pi, gamma=0.9, eps=1e-6, max_iters=10_000):
    """Find value function for given policy"""
    V = zeros_V()
    for _ in range(max_iters):
        delta = 0.0
        V_new = V.copy()
        for r, c in STATES:
            a = Pi[r][c]
            if a is None:
                continue
            exp_v = 0.0
            for p, nr, nc in transition_outcomes(r, c, a):
                exp_v += p * V[nr, nc]
            v_new = G[r][c] + gamma * exp_v
            delta = max(delta, abs(v_new - V[r, c]))
            V_new[r, c] = v_new
        V = V_new
        if delta < eps:
            break
    return V

def policy_improvement(V, gamma=0.9):
    """Find better policy given value function"""
    Pi, _ = greedy_policy_from_V(V, gamma)
    return Pi

def policy_iteration(gamma=0.9, eval_eps=1e-6, improv_max_iters=1_000):
    """Run policy iteration until convergence"""
    V0 = zeros_V()
    Pi = policy_improvement(V0, gamma)
    for _ in range(improv_max_iters):
        V = policy_evaluation(Pi, gamma=gamma, eps=eval_eps)
        Pi_new = policy_improvement(V, gamma)
        if all(Pi_new[r][c] == Pi[r][c] for r, c in STATES):
            return V, Pi_new
        Pi = Pi_new
    return V, Pi

# Run examples
V_vi_09, Pi_vi_09 = value_iteration(eps=1e-6, gamma=0.9)
print("Value Iteration (γ=0.9) — Values:")
print(format_values(V_vi_09))
print("\nValue Iteration (γ=0.9) — Greedy Policy:")
print(format_policy(Pi_vi_09))

V_vi_01, Pi_vi_01 = value_iteration(eps=1e-6, gamma=0.1)
print("\nValue Iteration (γ=0.1) — Greedy Policy:")
print(format_policy(Pi_vi_01))

V_pi_09, Pi_pi_09 = policy_iteration(gamma=0.9, eval_eps=1e-6)
print("\nPolicy Iteration (γ=0.9) — Values:")
print(format_values(V_pi_09))
print("\nPolicy Iteration (γ=0.9) — Optimal Policy:")
print(format_policy(Pi_pi_09))

V_pi_01, Pi_pi_01 = policy_iteration(gamma=0.1, eval_eps=1e-6)
print("\nPolicy Iteration (γ=0.1) — Optimal Policy:")
print(format_policy(Pi_pi_01))

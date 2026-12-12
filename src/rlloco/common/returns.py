import numpy as np

# Provient de ./notebooks/00_random_rollout.ipynb
def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """G_t = r_t + gamma * G_{t+1}, avec G_T = 0.   rewards : (T,) -> (T,)"""
    G = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0 # J'introduis running car pour t = T-1, G[t+1] = G[T] INDEX OUT OF RANGE
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        G[t] = running
    return G
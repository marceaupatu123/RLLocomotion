"""Construction de l'environnement."""
import gymnasium as gym

ENV_ID = "HalfCheetah-v5"

def make_env(env_id: str = ENV_ID, seed: int = 0, render_mode: str | None = None) -> gym.Env:
    """Crée l'env et le seed.

    Retourne un env dont :
      - observation_space : Box(17,) qui est l'espace S des états (float64 côté env -> à convertir en float32 pour torch)
      - action_space      : Box(6,) dans [-1, 1] qui représentent les torques appliqués sur les articulations de mon guépard 💪 (espace A des actions)
      - épisode           : 1000 pas, fin uniquement par `truncated` car le jaguar ne "meurt pas"
    """
    mon_env = gym.make(env_id, render_mode=render_mode)  # None = pas de rendu (rapide)
    mon_env.reset(seed=seed) # Pour éviter le sur-entrainement
    mon_env.action_space.seed(seed) # Rend reproductible
    return mon_env

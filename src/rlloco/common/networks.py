"""Réseaux : politique gaussienne et réseau de valeur."""
import torch
import torch.nn as nn
from torch.distributions import Independent, Normal


def mlp(sizes: list[int], activation: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    """MLP : Linear -> act -> ... -> Linear (PAS d'activation sur la dernière couche).

    sizes = [in, h1, h2, ..., out]
    """
    layers = []
    for i in range(len(sizes) - 2):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        layers.append(activation())
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """pi_theta(a|s) = N(mu_theta(s), diag(sigma^2)), sigma indépendant de s.

    - mu_theta : MLP obs_dim -> act_dim
    - log_sigma : nn.Parameter de forme (act_dim,)  (on paramètre log sigma
      pour garantir sigma > 0 sans contrainte)
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        self.mu_net = mlp([obs_dim] + list(hidden) + [act_dim])
        log_sigma_vector = torch.full((act_dim,), -0.5)
        self.log_sigma = nn.Parameter(log_sigma_vector) # On utilise le log pour garantir sigma > 0 sans contrainte

    def distribution(self, obs: torch.Tensor) -> Independent:
        """obs : (B, obs_dim) -> loi sur (B, act_dim), batch_shape (B,), event_shape (act_dim,).
        """
        mu = self.mu_net(obs)
        sigma = torch.exp(self.log_sigma)
        return Independent(Normal(mu, sigma), 1) # On retourne la policy


    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Pour COLLECTER : tire a ~ pi_theta(.|s).  obs : (obs_dim,) -> (act_dim,).

        L'action renvoyée n'est PAS clippée (le clipping se fait au moment
        de l'envoyer à l'env).
        """
        policy = self.distribution(obs)
        return policy.sample()


    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Pour APPRENDRE : log pi_theta(a|s), AVEC gradient.
        obs : (B, obs_dim), actions : (B, act_dim) -> (B,).
        """
        policy = self.distribution(obs)
        return policy.log_prob(actions)



class ValueNet(nn.Module):
    """V_phi(s) : MLP obs_dim -> 1."""

    def __init__(self, obs_dim: int, hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        sizes = [obs_dim] + list(hidden) + [1]
        self.net = mlp(sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs : (B, obs_dim) -> (B,) Chaque colonnes correspond à V_phi(s_t) et chaque lignes à un instant t"""
        return self.net(obs).squeeze(-1) # On squeeze pour avoir (B,) au lieu de (B,1)

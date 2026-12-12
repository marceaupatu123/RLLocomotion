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
        # TODO: self.mu_net = mlp(...), self.log_sigma = nn.Parameter(...)
        #       init suggérée : log_sigma = -0.5 (sigma ~ 0.6).
        raise NotImplementedError

    def distribution(self, obs: torch.Tensor) -> Independent:
        """obs : (B, obs_dim) -> loi sur (B, act_dim), batch_shape (B,), event_shape (act_dim,).

        Piège : Independent(Normal(...), 1) fait que log_prob SOMME sur la
        dimension d'action -> log_prob a la forme (B,), pas (B, act_dim).
        """
        # TODO: calculer mu (B, act_dim), sigma = exp(log_sigma) (broadcast),
        #       renvoyer Independent(Normal(mu, sigma), 1).
        raise NotImplementedError


class ValueNet(nn.Module):
    """V_phi(s) : MLP obs_dim -> 1."""

    def __init__(self, obs_dim: int, hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        sizes = [obs_dim] + list(hidden) + [1]
        self.net = mlp(sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs : (B, obs_dim) -> (B,) Chaque colonnes correspond à V_phi(s_t) et chaque lignes à un instant t"""
        return self.net(obs).squeeze(-1) # On squeeze pour avoir (B,) au lieu de (B,1)

# 🐆 Apprendre à un guépard à courir

**Étude comparative de deux façons d'optimiser une politique en contrôle continu. Descente de gradient (REINFORCE, PPO) vs optimisation "boîte noire" (Evolution Strategies), sur `HalfCheetah-v5` (MuJoCo).**

> 🚧 **Projet en cours.** J'apprends le Deep RL en le construisant brique par brique, sans bibliothèque de RL (pas de `stable-baselines3` ni de `rllib`).
> 
> Ce repo n'a pas beaucoup d'utilité pratique 😔

## La question

Un guépard simulé observe son état $s_t \in \mathbb{R}^{17}$ (angles, vitesses) et applique des couples moteurs $a_t \in [-1,1]^6$. Il reçoit à chaque pas :

$$r_t = \text{vitesse vers l'avant} - 0{,}1\,\lVert a_t \rVert^2$$

Comment trouver une politique $\pi_\theta(a \mid s)$ qui maximise $J(\theta) = \mathbb{E}\left[\sum_t \gamma^t r_t\right]$ ? Et que gagne-t-on ou perd-on selon qu'on utilise le gradient à travers $\log \pi_\theta$ ou qu'on perturbe directement les paramètres ?

## Ce que j'apprends

| Notion | Idée | État |
|---|---|---|
| Processus de décision markovien | états, actions, noyau de transition, retour actualisé | ✅ |
| Monte Carlo | $G_t = r_t + \gamma G_{t+1}$, calculé à rebours | ✅ |
| Temporal Difference | cible $r_t + \gamma V(s_{t+1})$ | ✅ (tabulaire) |
| Compromis biais-variance | MC non biaisé mais bruité, TD biaisé mais stable | ✅ |
| Approximation de fonction | remplacer la table $V$ par un réseau $V_\phi$, semi-gradient | ✅ |
| REINFORCE (retours normalisés) | théorème du gradient de politique | ✅ |
| REINFORCE avec baseline $V_\phi$ | réduire la variance avec un critique | ⏳ |
| PPO + GAE | objectif tronqué (*clipping*), estimation d'avantage | ⏳ |
| OpenAI-ES | gradient par lissage gaussien des paramètres | ⏳ |

## Premiers résultats

Une politique **aléatoire** obtient un retour moyen d'environ **−261** par épisode (écart-type ≈ 70, sur 10 épisodes et une seule seed). C'est la référence à battre (sinon je suis vraiment mauvais..).

J'ai ensuite entraîné un réseau $V_\phi$ à **évaluer** cette politique aléatoire, avec deux cibles (Monte Carlo et TD(0)). Sur un épisode de test, les deux estimations sont proches l'une de l'autre. Elles ne suivent pas les variations de $G_t$, qui n'est qu'un tirage bruité du retour dont $V$ est l'espérance.

## REINFORCE : il court… sur le dos 🙃

![Courbe d'apprentissage de REINFORCE](figures/reinforce_seed0.png)

*Score moyen (somme non actualisée des récompenses, 5 épisodes par itération) sur environ 730 itérations, soit à peu près 3,7 millions de pas. Une seule seed.*

La score (quasi proportionnel à la vitesse) d'environ −250 à environ +500. Néanmoins la courbe est très bruitée d'une itération à l'autre. REINFORCE a une variance élevée, et chaque point n'est une moyenne que sur 5 épisodes. Puis ça ralentit et semble plafonner (en regardant en 3D, le guépard a appris à courir sur le dos).

**Mon interprétation** : le gradient a augmenté la probabilité des actions qui rapportaient des points, y compris celles qui le mettent sur le dos, et diminué les autres, dont celles qui le gardaient debout. Une fois cette stratégie installée, en apprendre une autre demanderait de passer par une phase où le score baisse, ce que la montée de gradient évite. On est donc bloqué dans un optimum local. Le problème tout particulier de REINFORCE est qu'il est tellement bruité qu'il récompense le moindre comportement donnant de la vitesse et l'encourage puis réduit la variance et donc la capacité d'exploration.

## Contenu du dépôt

```
notebooks/
  00_random_rollout.ipynb          découverte de l'environnement, retours G_t
  01a_random_walk_tabulaire.ipynb  Monte Carlo contre TD(0) sur une marche aléatoire
  01_value_evaluation.ipynb        V_phi par réseau de neurones, MC contre TD(0)
src/rlloco/
  envs/                            création et seed de l'environnement
  common/                          réseaux, collecte, retours, seeds
  algos/                           REINFORCE
experiments/
  train_reinforce.py               entraînement et courbe
  watch.py                         vue 3D de la politique
```


## Références

- R. Sutton, A. Barto, *Reinforcement Learning: An Introduction*, 2e édition.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- J. Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2016.
- T. Salimans et al., *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*, 2017.
- OpenAI, *Spinning Up in Deep RL*.

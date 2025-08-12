# Fonctionnement détaillé de l'entraînement CartPole avec REINFORCE

## Vue d'ensemble

Le code implémente l'algorithme **REINFORCE** pour résoudre le problème CartPole de Gymnasium. 

L'objectif est d'apprendre au modèle (PolicyNet) de garder le pôle en équilibre sur un chariot mobile le plus longtemps possible.

## Start the application

Create a new virtual environment

```bash
python3 -m venv .venv
```

Activate virtual environment

```bash
source .venv/bin/activate
```

Install the dependencies

```bash
pip3 install -r requirements.txt
```

Run the main script

```bash
python3 main.py
```

## Architecture du modèle

```python
class PolicyNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),  # 4 input → 64 neurons
            nn.ReLU(),             # ReLU Activation
            nn.Linear(hidden, 1),  # 64 neurons → 1 output
            nn.Sigmoid()           # Output bewteen 0 and 1
        )
```

**Input (4 observations)** :
- Position du chariot
- Vitesse du chariot  
- Angle du pôle
- Vitesse angulaire du pôle

**Output** : action=1 = pousser à droite, action=0 = pousser à gauche

## Déroulement d'une époque complète

### 1. Initialisation de l'épisode

```python
obs, info = env.reset()
done = False
total_reward = 0.0
states, actions, rewards = [], [], []
```

A chaque nouvelle epochs il faut réintialisé l'environnement pour avoir des données différentes pour ne pas avoir un problème d'overfitting.

### 2. 

## Bibliography

- [Gymnasium - Cart Pole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [Gymnasium - Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/)
- [Wikipedia - Reinforce](https://fr.wikipedia.org/wiki/REINFORCE)
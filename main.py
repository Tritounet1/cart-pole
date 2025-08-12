import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from utils import get_device

device = get_device()

class PolicyNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        # Modèle: 4 -> 64 -> 1 (Sigmoïde)
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid()  # proba(action=1)
        )

    def forward(self, x):
        """

        Args:
            x: Tensor (batch, 4)
            return: probs in [0,1] (batch, 1)
        """
        return self.net(x)

def select_action(probs):
    """

    Args:
        probs: (batch,1) in [0,1]
        return: action tensor (batch,1) in {0,1}
    """
    dist = torch.distributions.Bernoulli(probs=probs.clamp(1e-6, 1-1e-6))
    action = dist.sample()
    log_prob = dist.log_prob(action)
    return action.long(), log_prob

def rl_update_episode(model, optimizer, states, actions, rewards, gamma=0.99):
    """

    Args:
        states: list of T tensors shape (4,) sur device
        actions: list of T scalars {0,1}
        rewards: list of T floats
    """
    model.train()
    optimizer.zero_grad()

    # 1) Returns-to-go (G_t)
    G = []
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        G.append(g)
    G.reverse()
    G = torch.tensor(G, dtype=torch.float32, device=device)

    # Normalisation (pour ne pas avoir d'overflow sur de grandes valeur)
    if len(G) > 1:
        G = (G - G.mean()) / (G.std(unbiased=False) + 1e-8)

    # 2) Log-probs de la trajectoire
    states_tensor = torch.stack(states).to(device)
    probs = model(states_tensor).squeeze(1)
    dist = torch.distributions.Bernoulli(probs=probs.clamp(1e-6, 1-1e-6))
    actions_tensor = torch.tensor(actions, dtype=torch.float32, device=device)
    log_probs = dist.log_prob(actions_tensor)

    # 3) Loss REINFORCE: - E[ log pi * G ]
    loss = -(log_probs * G).mean()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return float(loss.item())

def train_cartpole(num_episodes=50, render=False, lr=1e-3, hidden=64, gamma=0.99, max_steps=1000):
    """

    Args:
        num_episodes:
        render:
        lr:
        hidden:
        gamma:
        max_steps: limit to avoid overly long episodes
    """
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    model = PolicyNet(hidden=hidden).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    all_returns = []
    try:
        for ep in range(1, num_episodes + 1):
            obs, info = env.reset()
            done = False
            total_reward = 0.0

            states, actions, rewards = [], [], []

            for t in range(max_steps):
                # État -> tensor (1,4)
                x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    prob = model(x)                      # (1,1)
                action, _ = select_action(prob)          # (1,1) sur device
                a = int(action.item())                   # 0=left, 1=right

                next_obs, reward, terminated, truncated, info = env.step(a)
                done = terminated or truncated

                # Mémorise la transition
                states.append(x.squeeze(0))              # (4,)
                actions.append(a)
                rewards.append(float(reward))
                total_reward += reward

                obs = next_obs
                if done:
                    break

            # Update policy après l'épisode
            loss = rl_update_episode(model, optimizer, states, actions, rewards, gamma=gamma)
            all_returns.append(total_reward)
            print(f"Episode {ep:03d} | steps={len(rewards):3d} | reward={total_reward:6.1f} | loss={loss:8.4f}")

    finally:
        env.close()

    return model, all_returns

def play_with_render(model, max_steps=1000):
    """
    Play a complete episode of CartPole with real-time display using the trained model.
    
    Args:
        model: the trained model
        max_steps: limit to avoid overly long episodes
    """
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()
    total_reward = 0.0

    model.eval()
    with torch.no_grad():
        for step in range(max_steps):
            # État -> proba action=1
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)  # (1,4)
            prob = model(x)                                                         # (1,1) sur device
            action = 1 if prob.item() > 0.5 else 0

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

    env.close()
    print(f"Episode terminé | Total reward: {total_reward}")

if __name__ == "__main__":
    num_episodes = 1000
    max_steps = 500

    model, returns = train_cartpole(
        num_episodes=num_episodes,
        render=False,
        lr=0.001,
        hidden=64,
        gamma=0.99,
        max_steps=max_steps
    )

    play_with_render(
        model=model, 
        max_steps=max_steps
    )
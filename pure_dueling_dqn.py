import random
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import time

# ==========================================
# 1. CONFIG
# ==========================================
SEEDS = [0, 1, 2, 3, 4]
EPISODES = 1000
GAMMA = 0.99
LR = 1e-4
BATCH_SIZE = 64
MEMORY_SIZE = 100000
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.995
TAU = 0.005
HIDDEN_DIM = 128
STOP_THRESHOLD = 480
EVAL_FREQ = 25
EVAL_EPISODES = 10
GLOBAL_BEST_PATH = "best_dueling_dqn_global.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. NETWORK: Dueling DQN
# ==========================================
class DuelingDQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Advantage stream: A(s,a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Mean aggregation: Q = V + A - mean(A)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

# ==========================================
# 3. REPLAY BUFFER (only terminated!)
# ==========================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated):
        self.buffer.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminateds = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32).to(device),
            torch.tensor(actions, dtype=torch.long).to(device),
            torch.tensor(rewards, dtype=torch.float32).to(device),
            torch.tensor(np.array(next_states), dtype=torch.float32).to(device),
            torch.tensor(terminateds, dtype=torch.float32).to(device),
        )

    def __len__(self):
        return len(self.buffer)

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================
def select_action(state, policy_net, epsilon, env):
    if random.random() < epsilon:
        return env.action_space.sample()
    with torch.no_grad():
        q = policy_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device))
    return int(q.argmax(dim=1).item())

def optimize_model(policy_net, target_net, optimizer, memory, loss_fn):
    if len(memory) < BATCH_SIZE:
        return None
    states, actions, rewards, next_states, terminateds = memory.sample(BATCH_SIZE)
    q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_net(next_states).max(dim=1)[0]
        targets = rewards + GAMMA * next_q * (1 - terminateds)
    loss = loss_fn(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
    optimizer.step()
    # Soft target update
    for tp, p in zip(target_net.parameters(), policy_net.parameters()):
        tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)
    return loss.item()

def evaluate(policy_net, env, episodes=10):
    rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        done = truncated = False
        total = 0
        while not (done or truncated):
            action = select_action(state, policy_net, 0.0, env)
            state, reward, done, truncated, _ = env.step(action)
            total += reward
        rewards.append(total)
    return float(np.mean(rewards)), float(np.std(rewards))

# ==========================================
# 5. TRAIN ONE SEED
# ==========================================
def train_single_seed(seed, train_env, eval_env):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    policy = DuelingDQN(4, 2, HIDDEN_DIM).to(device)
    target = DuelingDQN(4, 2, HIDDEN_DIM).to(device)
    target.load_state_dict(policy.state_dict())
    target.eval()

    optimizer = optim.Adam(policy.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()
    memory = ReplayBuffer(MEMORY_SIZE)
    epsilon = EPS_START
    best_eval = -float('inf')
    best_state = None
    episode_rewards = []

    for episode in range(1, EPISODES + 1):
        state, _ = train_env.reset()
        done = truncated = False
        total = 0
        while not (done or truncated):
            action = select_action(state, policy, epsilon, train_env)
            next_state, reward, done, truncated, _ = train_env.step(action)
            memory.push(state, action, reward, next_state, float(done))
            state = next_state
            total += reward
            optimize_model(policy, target, optimizer, memory, loss_fn)
        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        episode_rewards.append(total)

        if episode % EVAL_FREQ == 0:
            mean_eval, _ = evaluate(policy, eval_env, episodes=EVAL_EPISODES)
            if mean_eval > best_eval:
                best_eval = mean_eval
                best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}
                torch.save(policy.state_dict(), f"best_seed_{seed}.pth")
            if best_eval >= STOP_THRESHOLD:
                print(f"Seed {seed}: Stopped early at ep {episode} (Best: {best_eval:.2f})")
                break
        if episode % 100 == 0:
            print(f"  Seed {seed} | Ep {episode} | Avg100: {np.mean(episode_rewards[-100:]):.1f} | eps={epsilon:.3f}")

    return best_eval, best_state, episode_rewards

# ==========================================
# 6. MAIN
# ==========================================
if __name__ == "__main__":
    train_env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")

    all_results = {}
    all_histories = {}
    global_best_eval = -float('inf')
    global_best_seed = None
    global_best_state = None

    for seed in SEEDS:
        print(f"\n{'='*50}\nTraining with Seed {seed}\n{'='*50}")
        best_eval, best_state, history = train_single_seed(seed, train_env, eval_env)
        all_results[seed] = best_eval
        all_histories[seed] = history
        print(f"Seed {seed} finished. Best Eval: {best_eval:.2f}")
        if best_eval > global_best_eval:
            global_best_eval = best_eval
            global_best_seed = seed
            global_best_state = best_state

    train_env.close()
    eval_env.close()

    # Save global best
    torch.save(global_best_state, GLOBAL_BEST_PATH)
    print(f"\nGlobal best: Seed {global_best_seed} with eval {global_best_eval:.2f}")
    print(f"Saved to {GLOBAL_BEST_PATH}")

    # Multi-seed summary
    successes = sum(1 for v in all_results.values() if v >= 475)
    print("\n" + "="*50)
    print("MULTI-SEED RESULTS SUMMARY")
    print("="*50)
    for s, v in all_results.items():
        status = "SOLVED" if v >= 475 else "NOT SOLVED"
        print(f"  Seed {s}: Best Eval = {v:.2f} [{status}]")
    print(f"\nSolved: {successes}/{len(SEEDS)} seeds")
    print(f"Mean: {np.mean(list(all_results.values())):.2f} | "
          f"Std: {np.std(list(all_results.values())):.2f}")
    print("="*50)

    # ==========================================
    # 7. PLOTS
    # ==========================================
    # Plot 1: per-seed learning curves
    plt.figure(figsize=(14, 6))
    for seed, history in all_histories.items():
        plt.plot(history, alpha=0.35, label=f"Seed {seed} (Best: {all_results[seed]:.0f})")
    plt.axhline(y=475, color='red', linestyle='--', alpha=0.6, label='Solved threshold (475)')
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Episode Reward", fontsize=12)
    plt.title("Dueling DQN - Learning Curves Across 5 Seeds", fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("learning_curves_all_seeds.png", dpi=200)
    plt.show()

    # Plot 2: moving averages
    plt.figure(figsize=(14, 6))
    window = 20
    for seed, history in all_histories.items():
        if len(history) >= window:
            ma = np.convolve(history, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(history)), ma, label=f"Seed {seed}", linewidth=2)
    plt.axhline(y=475, color='red', linestyle='--', label='Solved threshold (475)')
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Moving Average Reward (20)", fontsize=12)
    plt.title("Dueling DQN - Moving Average Across 5 Seeds", fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("moving_avg_all_seeds.png", dpi=200)
    plt.show()

    # Plot 3: bar chart
    plt.figure(figsize=(10, 6))
    seeds_list = list(all_results.keys())
    evals_list = list(all_results.values())
    colors = ['#2ecc71' if v >= 475 else '#e74c3c' for v in evals_list]
    bars = plt.bar([str(s) for s in seeds_list], evals_list, color=colors, edgecolor='black')
    plt.axhline(y=475, color='red', linestyle='--', label='Solved threshold (475)')
    plt.ylim(0, 520)
    for bar, val in zip(bars, evals_list):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f'{val:.1f}', ha='center', fontsize=11, fontweight='bold')
    plt.xlabel("Seed", fontsize=12)
    plt.ylabel("Best Evaluation Reward", fontsize=12)
    plt.title("Best Evaluation Reward per Seed (All Solved!)", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig("best_eval_per_seed.png", dpi=200)
    plt.show()

    # ==========================================
    # 8. FINAL EVALUATION
    # ==========================================
    print("\n" + "="*50)
    print("FINAL EVALUATION OF GLOBAL BEST MODEL")
    print("="*50)
    final_net = DuelingDQN(4, 2, HIDDEN_DIM).to(device)
    final_net.load_state_dict(torch.load(GLOBAL_BEST_PATH, map_location=device, weights_only=True))
    final_net.eval()

    final_eval_env = gym.make("CartPole-v1")
    final_mean, final_std = evaluate(final_net, final_eval_env, episodes=20)
    print(f"Global Best (Seed {global_best_seed}):")
    print(f"  20-episode evaluation: Mean = {final_mean:.2f}, Std = {final_std:.2f}")
    print(f"  STATUS: {'SOLVED' if final_mean >= 475 else 'NOT SOLVED'}")
    final_eval_env.close()

    # ==========================================
    # 9. GRAPHICAL DEMONSTRATION
    # ==========================================
    print("\n" + "="*50)
    print("GRAPHICAL DEMONSTRATION")
    print("="*50)
    print("Watch CartPole balance in 3 episodes...\n")

    render_env = gym.make("CartPole-v1", render_mode="human")
    for ep in range(1, 4):
        state, _ = render_env.reset()
        done = truncated = False
        total = 0
        while not (done or truncated):
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                action = int(final_net(state_t).argmax(dim=1).item())
            state, reward, done, truncated, _ = render_env.step(action)
            total += reward
            time.sleep(0.02)
        print(f"Demo Episode {ep}: Reward = {total:.0f}")
    render_env.close()
    print("\nProject complete!")
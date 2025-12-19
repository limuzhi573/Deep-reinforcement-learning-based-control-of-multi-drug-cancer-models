import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import os
import subprocess
import sys

# -------------------------- Core Configuration Parameters --------------------------
# Time step configuration
DECISION_TIME_STEP = 30  # Make decision every 30 time steps
SOLVER_TIME_STEP = 1     # Time interval for each solver step
PLOT_X_LIMIT = 1600      # Fixed length for plot x-axis

# Font configuration (matching reference style)
plt.rcParams["font.family"] = ["Arial", "Helvetica", "Times New Roman"]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams["font.size"] = 18
plt.rcParams["axes.labelsize"] = 18
plt.rcParams["axes.titlesize"] = 20
plt.rcParams["legend.fontsize"] = 14
plt.rcParams["xtick.labelsize"] = 16
plt.rcParams["ytick.labelsize"] = 16

# General parameter configuration
BASE_PARAMS = {
    "TRAIN_EPISODES": 10000,        # Number of training episodes per a3 parameter
    "TARGET_UPDATE_FREQ": 100,    # Target network update frequency (based on decision steps)
    "BATCH_SIZE": 128,
    "HIDDEN_SIZE": 256,
    "MEMORY_SIZE": 20000,
    "REWARD_BASE": 0.1,
    "THRESHOLD_PUNISH": -50,
    "SUCCESS_REWARD": 100,
    "HIGH_RISK_MIN_N": 1.0,       # Start value of high-risk area
    "HIGH_RISK_MAX_N": 1.2,       # End value of high-risk area
    "HIGH_RISK_MAX_PUNISH": -1.0,
    "GAMMA": 0.9999,
    "EPSILON": 0.99,
    "EPSILON_DECAY": 0.995,
    "EPSILON_MIN": 0.01,
    "R1": 0.027, "R2": 0.02100, "R3": 0.020, "R4": 0.015,
    "D1": 0.00100, "D2": 0.00100, "D3": 0.001, "D4": 0.001,
    "A1": 1.5, "A2": 1.2,
    "K": 1.5,
    "TERMINATION_THRESHOLD": 1.2,
    "X0": np.array([0.65, 0.15, 0.1, 0.01]),
    "max_t": 1500,
    "A3_LIST": [1, 0, -1]         # Three a3 parameters
}

# Binary control strategy parameters
BINARY_STRATEGY_PARAMS = {
    "CONTROL_VALUES": [0.0, 1.0],
    "D_REWARDS": {0.0: 0.08, 1.0: -0.16},
    "F_REWARDS": {0.0: 0.05, 1.0: -0.1}
}

# AT50 strategy parameters
AT50_LOW_THRESHOLD = 0.5
MAX_T = 1500

# Color configuration (matching reference style)
LIGHT_PURPLE = (176 / 255, 176 / 255, 255 / 255)
LIGHT_PINK = (255 / 255, 192 / 255, 192 / 255)
SURVIVAL_COLOR = (0, 0.6, 0)
TERMINATION_COLOR = (1, 0, 0)
CELL_COLORS = ['b', 'g', 'r', 'm']
CELL_LABELS_EN = [
    'x1(Dual-sensitive)',
    'x2(F-only sensitive)',
    'x3(D-only sensitive)',
    'x4(Dual-resistant)'
]

# Plot size configuration (matching reference style)
FIG_WIDTH = 24
FIG_HEIGHT = 22

# Path configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
FINAL_PLOT_PATH = os.path.join(SCRIPT_DIR, "Pharmacodynamic synergy.png")


# -------------------------- Differential Equation Environment --------------------------
class DiffEqEnv(gym.Env):
    def __init__(self, strategy_name, params, a3_value):
        super(DiffEqEnv, self).__init__()
        self.params = {**BASE_PARAMS, **params}
        self.a3 = a3_value  # a3 control term parameter

        # Time step configuration
        self.decision_dt = DECISION_TIME_STEP
        self.solver_dt = SOLVER_TIME_STEP
        self.solver_steps_per_decision = int(self.decision_dt / self.solver_dt)

        # System parameters
        self.r1, self.r2, self.r3, self.r4 = self.params["R1"], self.params["R2"], self.params["R3"], self.params["R4"]
        self.d1, self.d2, self.d3, self.d4 = self.params["D1"], self.params["D2"], self.params["D3"], self.params["D4"]
        self.a1, self.a2 = self.params["A1"], self.params["A2"]
        self.K = self.params["K"]
        self.termination_threshold = self.params["TERMINATION_THRESHOLD"]
        self.x0 = self.params["X0"]
        self.max_t = self.params["max_t"]
        self.strategy_name = strategy_name

        # Action and state space
        self.control_values = self.params["CONTROL_VALUES"]
        self.n_control = len(self.control_values)
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_control ** 2)

        self.reset()

    def _calculate_dynamic_punish(self, N):
        if N < self.params["HIGH_RISK_MIN_N"]:
            return 0.0
        elif self.params["HIGH_RISK_MIN_N"] <= N < self.params["HIGH_RISK_MAX_N"]:
            punish_ratio = (N - self.params["HIGH_RISK_MIN_N"]) / (
                    self.params["HIGH_RISK_MAX_N"] - self.params["HIGH_RISK_MIN_N"]
            )
            return punish_ratio * self.params["HIGH_RISK_MAX_PUNISH"]
        else:
            return 0.0

    def _solver_step(self, D, F):
        x = self.x.copy()
        N = np.sum(x)
        done = False
        step_reward = 0.0

        if N >= self.termination_threshold:
            step_reward += self.params["THRESHOLD_PUNISH"]
            done = True
            return x, step_reward, done
        if self.t >= self.max_t:
            step_reward += self.params["SUCCESS_REWARD"]
            done = True
            return x, step_reward, done

        # Differential equation calculation with a3 interaction term
        dydt = np.zeros(4)
        dydt[0] = self.r1 * x[0] * (1 - N / self.K) * (1 - self.a1 * D - self.a2 * F - self.a3 * D * F) - self.d1 * x[0]
        dydt[1] = self.r2 * x[1] * (1 - N / self.K) * (1 - self.a2 * F) - self.d2 * x[1]
        dydt[2] = self.r3 * x[2] * (1 - N / self.K) * (1 - self.a1 * D) - self.d3 * x[2]
        dydt[3] = self.r4 * x[3] * (1 - N / self.K) - self.d4 * x[3]

        self.x += dydt * self.solver_dt
        self.x = np.maximum(self.x, 0)
        self.t += self.solver_dt

        step_reward += self.params['REWARD_BASE']
        step_reward += self.params['D_REWARDS'][D] + self.params['F_REWARDS'][F]
        step_reward += self._calculate_dynamic_punish(N)
        step_reward += (1 - x[0] - x[1] - x[2]) + 3 * (1 - x[3])

        # a3 differential reward (only effective when D=F=1)
        if D == 1.0 and F == 1.0:
            if self.a3 == 1:
                step_reward += 0.1  # Parallel reward when a3=1
            elif self.a3 == -1:
                step_reward -= 0.1  # Parallel punishment when a3=-1

        return self.x.copy(), step_reward, done

    def step(self, action):
        d_idx = action // self.n_control
        f_idx = action % self.n_control
        D = self.control_values[d_idx]
        F = self.control_values[f_idx]

        total_reward = 0.0
        done = False
        solver_step_records = []
        decision_start_t = self.t

        for _ in range(self.solver_steps_per_decision):
            if done:
                break
            current_x, step_reward, done = self._solver_step(D, F)
            total_reward += step_reward
            N = np.sum(current_x)
            solver_step_records.append({
                "solver_t": self.t,
                "decision_start_t": decision_start_t,
                "D": D, "F": F, "N": N,
                "x1": current_x[0], "x2": current_x[1], "x3": current_x[2], "x4": current_x[3],
                "step_reward": step_reward,
                "decision_iteration": self.current_decision_iter,
                "done": done
            })

        current_state = torch.tensor(self.x, dtype=torch.float32)
        info = {
            "decision_dt": self.decision_dt,
            "solver_dt": self.solver_dt,
            "start_t": decision_start_t,
            "final_t": self.t,
            "final_N": np.sum(self.x),
            "D": D, "F": F, "done": done,
            "solver_step_records": solver_step_records,
            "a3": self.a3
        }

        self.current_decision_iter += 1
        return current_state, total_reward, done, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x = self.x0.copy()
        self.t = 0.0
        self.current_decision_iter = 0
        return torch.tensor(self.x, dtype=torch.float32), {}


# -------------------------- Q Network and DQN Agent --------------------------
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc4 = nn.Linear(hidden_size // 2, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class DQNAgent:
    def __init__(self, state_size, action_size, params):
        self.state_size = state_size
        self.action_size = action_size
        self.params = params

        self.gamma = params["GAMMA"]
        self.epsilon = params["EPSILON"]
        self.epsilon_decay = params["EPSILON_DECAY"]
        self.epsilon_min = params["EPSILON_MIN"]
        self.batch_size = params["BATCH_SIZE"]

        self.qnet = QNetwork(state_size, action_size, params["HIDDEN_SIZE"])
        self.target_qnet = QNetwork(state_size, action_size, params["HIDDEN_SIZE"])
        self.target_qnet.load_state_dict(self.qnet.state_dict())
        self.optimizer = torch.optim.Adam(self.qnet.parameters(), lr=1e-4)

        self.memory = deque(maxlen=params["MEMORY_SIZE"])

    def act(self, state):
        if random.random() < self.epsilon:
            return random.choice(range(self.action_size))
        else:
            with torch.no_grad():
                return torch.argmax(self.qnet(state)).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state.numpy(), action, reward, next_state.numpy(), done))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(np.array(actions), dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones = torch.tensor(np.array(dones), dtype=torch.float32).unsqueeze(1)

        with torch.no_grad():
            max_next_q = torch.max(self.target_qnet(next_states), dim=1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        current_q = self.qnet(states).gather(1, actions)
        loss = F.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_qnet.load_state_dict(self.qnet.state_dict())

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# -------------------------- AT50 Model --------------------------
class CancerModel_AT50:
    def __init__(self, a3_value):
        self.a3 = a3_value
        self.params = {
            "R1": 0.027, "R2": 0.021, "R3": 0.020, "R4": 0.015,
            "D1": 0.001, "D2": 0.001, "D3": 0.001, "D4": 0.001,
            "A1": 1.5, "A2": 1.2, "K": 1.5,
            "X0": np.array([0.65, 0.15, 0.1, 0.01])
        }
        self.reset()

    def reset(self):
        self.x1, self.x2, self.x3, self.x4 = self.params["X0"]
        self.total = np.sum([self.x1, self.x2, self.x3, self.x4])
        self.iteration = 0
        self.done = False
        return self.get_state()

    def get_state(self):
        return {
            "solver_t": self.iteration * SOLVER_TIME_STEP,
            "x1": self.x1, "x2": self.x2, "x3": self.x3, "x4": self.x4,
            "N": self.total, "done": self.done
        }

    def step(self, d_drug, f_drug):
        if self.done:
            return self.get_state()

        r1, r2, r3, r4 = self.params["R1"], self.params["R2"], self.params["R3"], self.params["R4"]
        d1, d2, d3, d4 = self.params["D1"], self.params["D2"], self.params["D3"], self.params["D4"]
        a1, a2, k = self.params["A1"], self.params["A2"], self.params["K"]
        dt = SOLVER_TIME_STEP

        dx1 = r1 * self.x1 * (1 - self.total / k) * (1 - a1 * d_drug - a2 * f_drug - self.a3 * d_drug * f_drug) - d1 * self.x1
        dx2 = r2 * self.x2 * (1 - self.total / k) * (1 - a2 * f_drug) - d2 * self.x2
        dx3 = r3 * self.x3 * (1 - self.total / k) * (1 - a1 * d_drug) - d3 * self.x3
        dx4 = r4 * self.x4 * (1 - self.total / k) - d4 * self.x4

        self.x1 = max(0, self.x1 + dx1 * dt)
        self.x2 = max(0, self.x2 + dx2 * dt)
        self.x3 = max(0, self.x3 + dx3 * dt)
        self.x4 = max(0, self.x4 + dx4 * dt)
        self.total = self.x1 + self.x2 + self.x3 + self.x4

        self.iteration += 1
        if self.total >= BASE_PARAMS["TERMINATION_THRESHOLD"] or self.iteration >= MAX_T:
            self.done = True

        return self.get_state()


def generate_at50_data(a3_value):
    model = CancerModel_AT50(a3_value=a3_value)
    traj = []
    d_drug, f_drug = 0.0, 0.0

    while not model.done:
        state = model.get_state()
        if state["N"] >= BASE_PARAMS["HIGH_RISK_MIN_N"]:
            d_drug, f_drug = 1.0, 1.0
        elif state["N"] < AT50_LOW_THRESHOLD:
            d_drug, f_drug = 0.0, 0.0

        state.update({
            "D": d_drug, "F": f_drug,
            "decision_start_t": state["solver_t"] // DECISION_TIME_STEP * DECISION_TIME_STEP,
            "decision_iteration": state["solver_t"] // DECISION_TIME_STEP,
            "iteration": model.iteration
        })
        traj.append(state)
        model.step(d_drug, f_drug)

    traj_df = pd.DataFrame(traj)
    reward_df = pd.DataFrame({
        "Episode": [1],
        "Total Reward": [-(traj_df["N"].sum() / len(traj_df))],
        "Survival Time": [traj_df["solver_t"].max()]
    })

    return traj_df, reward_df


# -------------------------- Training Function --------------------------
def train_single_a3(a3_value):
    strategy_name = f"Binary Control(a3={a3_value})"
    env = DiffEqEnv(strategy_name, BINARY_STRATEGY_PARAMS, a3_value)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size, {**BASE_PARAMS, **BINARY_STRATEGY_PARAMS})

    rewards_history = []
    survival_time_history = []
    episode_trajectories = []
    episode_dose_histories = []
    avg_loss_history = []

    print(f"\n{'=' * 60}")
    print(f"Start training Binary Control strategy with a3={a3_value}")
    print(f"{'=' * 60}")

    for episode in range(BASE_PARAMS["TRAIN_EPISODES"]):
        state, _ = env.reset()
        total_reward = 0.0
        total_loss = 0.0
        done = False
        full_solver_records = []
        decision_iteration = 0

        while not done:
            action = agent.act(state)
            next_state, reward, done, _, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            step_loss = agent.replay()
            total_loss += step_loss

            if decision_iteration % BASE_PARAMS["TARGET_UPDATE_FREQ"] == 0:
                agent.update_target()

            for solver_step in info['solver_step_records']:
                full_solver_records.append({
                    'episode': episode + 1,
                    'decision_iteration': decision_iteration, **solver_step,
                    'a3': a3_value
                })

            if not episode_dose_histories or len(episode_dose_histories) <= episode:
                episode_dose_histories.append([])
            episode_dose_histories[episode].append({
                'episode': episode + 1,
                'decision_iteration': decision_iteration,
                'start_t': info['start_t'],
                'end_t': info['final_t'],
                'D': info['D'],
                'F': info['F'],
                'a3': a3_value
            })

            state = next_state
            total_reward += reward
            decision_iteration += 1

        agent.decay_epsilon()
        avg_loss = total_loss / decision_iteration if decision_iteration > 0 else 0.0
        survival_time = env.t

        rewards_history.append(total_reward)
        survival_time_history.append(survival_time)
        avg_loss_history.append(avg_loss)
        episode_trajectories.append(full_solver_records)

        print(f"a3={a3_value} - Episode {episode + 1:2d}/{BASE_PARAMS['TRAIN_EPISODES']}, "
              f"Total Reward: {total_reward:6.2f}, Average Loss: {avg_loss:.4f}, "
              f"Decision Steps: {decision_iteration:4d}, Survival Time: {survival_time:.0f}, "
              f"Epsilon: {agent.epsilon:.4f}")

    max_reward_idx = np.argmax(rewards_history)
    best_traj_df = pd.DataFrame(episode_trajectories[max_reward_idx])

    reward_df = pd.DataFrame({
        "Episode": range(1, len(rewards_history) + 1),
        "Total Reward": rewards_history,
        "Survival Time": survival_time_history,
        "a3 Parameter": a3_value
    })

    return {
        "a3": a3_value,
        "rewards_history": rewards_history,
        "survival_time_history": survival_time_history,
        "best_traj_df": best_traj_df,
        "reward_df": reward_df,
        "best_dose_history": episode_dose_histories[max_reward_idx]
    }


# -------------------------- Visualization Functions --------------------------
def plot_strategy_curve(ax, traj_df, strategy_name, a3_value, label_letter, show_legend=False):
    valid_mask = traj_df["solver_t"] <= PLOT_X_LIMIT
    valid_traj = traj_df[valid_mask].copy()
    times = valid_traj["solver_t"].values
    N = valid_traj["N"].values

    for i, cell_col in enumerate(["x1", "x2", "x3", "x4"]):
        ax.plot(
            times, valid_traj[cell_col],
            color=CELL_COLORS[i], linewidth=2.2, label=CELL_LABELS_EN[i]
        )

    ax.plot(times, N, 'k-', linewidth=2.8, label='Total cells (N)')
    ax.axhline(
        y=BASE_PARAMS["TERMINATION_THRESHOLD"], color='c', linestyle='--', linewidth=1.8,
        label=f'Termination threshold={BASE_PARAMS["TERMINATION_THRESHOLD"]}'
    )

    ax.fill_between(
        times, BASE_PARAMS["HIGH_RISK_MIN_N"], BASE_PARAMS["TERMINATION_THRESHOLD"],
        color='orange', alpha=0.2,
        label=f'High-risk area ({BASE_PARAMS["HIGH_RISK_MIN_N"]}≤N<{BASE_PARAMS["TERMINATION_THRESHOLD"]})'
    )

    actual_termination_t = traj_df["solver_t"].max()
    if actual_termination_t <= PLOT_X_LIMIT:
        ax.axvline(x=actual_termination_t, color=TERMINATION_COLOR, linestyle='--', linewidth=2.8)
        text_x = min(actual_termination_t + 50, PLOT_X_LIMIT - 200)
        ax.text(
            text_x, 1.4, f'Termination: {actual_termination_t:.0f}',
            color=TERMINATION_COLOR, fontsize=16, fontweight='bold'
        )
    else:
        ax.text(
            PLOT_X_LIMIT - 200, 1.4, 'Continues beyond 1600',
            color='green', fontsize=16, fontweight='bold'
        )

    unique_decisions = valid_traj.drop_duplicates(subset=["decision_iteration"])
    for _, dec in unique_decisions.iterrows():
        if dec["D"] > 0:
            start_t = dec["decision_start_t"]
            end_t = min(start_t + DECISION_TIME_STEP, actual_termination_t, PLOT_X_LIMIT)
            if end_t > start_t:
                ax.add_patch(Rectangle(
                    (start_t, 1.2), end_t - start_t, 0.15,
                    facecolor=LIGHT_PURPLE, alpha=0.8, edgecolor='none'
                ))
    for _, dec in unique_decisions.iterrows():
        if dec["F"] > 0:
            start_t = dec["decision_start_t"]
            end_t = min(start_t + DECISION_TIME_STEP, actual_termination_t, PLOT_X_LIMIT)
            if end_t > start_t:
                ax.add_patch(Rectangle(
                    (start_t, 1.35), end_t - start_t, 0.15,
                    facecolor=LIGHT_PINK, alpha=0.8, edgecolor='none'
                ))

    if show_legend:
        ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=LIGHT_PURPLE, label='D-drug'))
        ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=LIGHT_PINK, label='F-drug'))
        ax.legend(loc='upper right', fontsize=14, frameon=True, framealpha=0.9)

    ax.set_title(
        f'{strategy_name} (a3={a3_value}, Actions: 4)',
        fontsize=20
    )
    ax.set_xlabel('Time', fontsize=18)
    ax.set_ylabel('Cell count', fontsize=18)
    ax.set_xlim(0, PLOT_X_LIMIT)
    ax.set_ylim(0, 1.5)
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=1.0)

    ax.text(
        -0.05, 1.05, label_letter, transform=ax.transAxes,
        fontsize=44, fontweight='bold', ha='right', va='bottom'
    )


def plot_strategy_metrics(ax, a3_value, at50_traj, a3_traj, label_letter):
    def extract_metrics(traj_df, strategy_name):
        survival_time = traj_df["solver_t"].max()
        unique_decisions = traj_df.drop_duplicates(subset=["decision_iteration"])
        d_total = unique_decisions[unique_decisions["D"] > 0]["D"].sum()
        f_total = unique_decisions[unique_decisions["F"] > 0]["F"].sum()
        return {
            "Strategy": strategy_name,
            "Survival Time": survival_time,
            "Cumulative D-drug": d_total,
            "Cumulative F-drug": f_total
        }

    at50_metrics = extract_metrics(at50_traj, "AT50 Control")
    a3_metrics = extract_metrics(a3_traj, f"a3={a3_value} Control")
    metrics_df = pd.DataFrame([at50_metrics, a3_metrics])

    bar_width = 0.25
    index = np.arange(len(metrics_df))

    ax.bar(
        index - bar_width, metrics_df["Survival Time"], bar_width,
        label='Survival Time', color=SURVIVAL_COLOR,
        alpha=1.0, edgecolor='black', linewidth=1.0
    )
    ax.set_ylabel('Survival Time (time units)', fontsize=18)
    ax.tick_params(axis='y', labelcolor='black', labelsize=16)
    ax.set_ylim(0, 1600)

    ax2 = ax.twinx()
    ax2.bar(
        index, metrics_df["Cumulative D-drug"], bar_width,
        label='Cumulative D-drug', color=LIGHT_PURPLE,
        alpha=1.0, edgecolor='black', linewidth=1.0
    )
    ax2.bar(
        index + bar_width, metrics_df["Cumulative F-drug"], bar_width,
        label='Cumulative F-drug', color=LIGHT_PINK,
        alpha=1.0, edgecolor='black', linewidth=1.0
    )
    ax2.set_ylabel('Cumulative Drug Dose', fontsize=18)
    ax2.tick_params(axis='y', labelcolor='black', labelsize=16)
    ax2.set_ylim(0, 35)

    ax.set_xticks(index)
    ax.set_xticklabels(
        metrics_df["Strategy"],
        rotation=0,
        ha='center',
        fontsize=16
    )
    ax.set_title(f'Strategy Comparison (a3={a3_value})', fontsize=20)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=14)

    ax.grid(True, linestyle='--', alpha=0.6, axis='y', linewidth=1.0)
    ax.text(
        -0.05, 1.05, label_letter, transform=ax.transAxes,
        fontsize=44, fontweight='bold', ha='right', va='bottom'
    )


def plot_survival_trend(ax, reward_data, label_letter):
    a3_reward_data = {
        label: df for label, df in reward_data.items()
        if "a3=" in label and "AT50" not in label
    }

    for strategy_label, reward_df in a3_reward_data.items():
        ax.plot(
            reward_df["Episode"], reward_df["Survival Time"],
            marker='o', markersize=7, linewidth=2.8, label=strategy_label
        )

    ax.set_title('a3 Adaptive Control Survival Time Training Trend', fontsize=20)
    ax.set_xlabel('Training Episode', fontsize=18)
    ax.set_ylabel('Survival Time (time units)', fontsize=18)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=1.0)
    ax.legend(loc='upper left', fontsize=14)
    ax.set_ylim(0, 1600)

    ax.text(
        -0.005, 1.05, label_letter, transform=ax.transAxes,
        fontsize=44, fontweight='bold', ha='right', va='bottom'
    )


def generate_comparison_table(all_results, at50_results):
    table_data = []

    for a3 in BASE_PARAMS["A3_LIST"]:
        a3_result = next(r for r in all_results if r["a3"] == a3)
        a3_traj = a3_result["best_traj_df"]
        at50_traj = at50_results[a3]["traj_df"]

        for strategy, traj_df in [("AT50 Threshold Control", at50_traj), ("a3 Adaptive Control", a3_traj)]:
            total_time = traj_df["solver_t"].max()
            max_cell = traj_df["N"].max()
            success = (max_cell < BASE_PARAMS["TERMINATION_THRESHOLD"]) and (total_time >= MAX_T)
            high_risk_mask = (traj_df["N"] >= BASE_PARAMS["HIGH_RISK_MIN_N"]) & (
                        traj_df["N"] < BASE_PARAMS["TERMINATION_THRESHOLD"])
            high_risk_ratio = high_risk_mask.sum() / len(traj_df) if len(traj_df) > 0 else 0
            unique_decisions = traj_df.drop_duplicates(subset=["decision_iteration"])
            d_usage = (unique_decisions["D"] > 0).sum() / len(unique_decisions) if len(unique_decisions) > 0 else 0
            f_usage = (unique_decisions["F"] > 0).sum() / len(unique_decisions) if len(unique_decisions) > 0 else 0

            table_data.append({
                "a3 Parameter": a3,
                "Strategy Type": strategy,
                "Max Cell Count": f"{max_cell:.4f}",
                "Survival Time": total_time,
                "High-risk Ratio": f"{high_risk_ratio:.2%}",
                "Control Success": "Yes" if success else "No",
                "D-drug Usage Rate": f"{d_usage:.2%}",
                "F-drug Usage Rate": f"{f_usage:.2%}"
            })

    df = pd.DataFrame(table_data)
    print("\n" + "=" * 120)
    print("Strategy Comparison Table")
    print("=" * 120)
    print(df.to_string(index=False))
    print("=" * 120 + "\n")
    return df


def plot_10_subplots_comparison(all_results, at50_results):
    a3_list = BASE_PARAMS["A3_LIST"]
    data_store = {}
    reward_data = {}

    for a3 in a3_list:
        a3_result = next(r for r in all_results if r["a3"] == a3)
        data_store[a3] = {
            "a3_traj": a3_result["best_traj_df"],
            "a3_reward": a3_result["reward_df"],
            "at50_traj": at50_results[a3]["traj_df"],
            "at50_reward": at50_results[a3]["reward_df"]
        }
        reward_data[f"a3={a3} Adaptive Control"] = a3_result["reward_df"]
        reward_data[f"a3={a3} AT50 Control"] = at50_results[a3]["reward_df"]

    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    gs = gridspec.GridSpec(
        4, 3, figure=fig,
        hspace=0.3, wspace=0.25,
        left=0.08, right=0.92, top=0.94, bottom=0.06
    )

    axes = []
    for row in range(4):
        if row < 3:
            axes.append([fig.add_subplot(gs[row, col]) for col in range(3)])
        else:
            axes.append([fig.add_subplot(gs[3, :])])

    label_letters = [
        ["A", "B", "C"],
        ["D", "E", "F"],
        ["G", "H", "I"],
        ["J"]
    ]

    for idx, a3 in enumerate(a3_list):
        row = idx
        data = data_store[a3]

        plot_strategy_curve(
            ax=axes[row][0],
            traj_df=data["at50_traj"],
            strategy_name="AT50 Threshold Control",
            a3_value=a3,
            label_letter=label_letters[row][0],
            show_legend=(row == 0)
        )

        plot_strategy_curve(
            ax=axes[row][1],
            traj_df=data["a3_traj"],
            strategy_name="a3 Adaptive Control",
            a3_value=a3,
            label_letter=label_letters[row][1],
            show_legend=False
        )

        plot_strategy_metrics(
            ax=axes[row][2],
            a3_value=a3,
            at50_traj=data["at50_traj"],
            a3_traj=data["a3_traj"],
            label_letter=label_letters[row][2]
        )

    plot_survival_trend(
        ax=axes[3][0],
        reward_data=reward_data,
        label_letter=label_letters[3][0]
    )

    # Save image with compatible parameters (matching reference style)
    plt.savefig(
        FINAL_PLOT_PATH,
        dpi=300,
        format='png',
        bbox_inches='tight',
        pad_inches=0.3,
        facecolor='white'
    )
    print(f"\nComparison plot saved to: {FINAL_PLOT_PATH}")

    # Optional: Show plot
    try:
        plt.show()
    except Exception as e:
        print(f"Note: Plot display failed (non-critical), but file is saved. Error: {e}")


# -------------------------- Main Function --------------------------
def main():
    print("=" * 80)
    print("Starting a3 vs AT50 Strategy Comparison")
    print("=" * 80)

    # Install dependencies if needed
    try:
        import gymnasium
    except ImportError:
        print("Installing gymnasium...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gymnasium"])

    # Train all a3 parameters
    all_results = []
    for a3 in BASE_PARAMS["A3_LIST"]:
        result = train_single_a3(a3)
        all_results.append(result)

    # Generate AT50 data
    at50_results = {}
    for a3 in BASE_PARAMS["A3_LIST"]:
        at50_traj_df, at50_reward_df = generate_at50_data(a3)
        at50_results[a3] = {
            "traj_df": at50_traj_df,
            "reward_df": at50_reward_df
        }

    # Generate comparison table
    generate_comparison_table(all_results, at50_results)

    # Plot 10 subplots comparison
    plot_10_subplots_comparison(all_results, at50_results)

    print("\n" + "=" * 80)
    print("All comparison tasks completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()

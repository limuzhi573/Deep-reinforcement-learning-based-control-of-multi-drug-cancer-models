import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import random
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# -------------------------- Parameter Configuration --------------------------
DECISION_TIME_STEP = 30
SOLVER_TIME_STEP = 1
PLOT_X_LIMIT = 1600
TERMINATION_THRESHOLD = 1.2
MAX_T = 1600

# RL Parameters
TRAIN_EPISODES = 10000
TARGET_UPDATE_FREQ = 10
BATCH_SIZE = 64
HIDDEN_SIZE = 128
MEMORY_SIZE = 10000
REWARD_BASE = 0.1
THRESHOLD_PUNISH = -50
HIGH_RISK_MIN_N = 1.0
HIGH_RISK_MAX_N = 1.2
HIGH_RISK_MAX_PUNISH = -1.0
SUCCESS_REWARD = 100
GAMMA = 0.9999
EPSILON = 0.99
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01

# Cycle Strategy Parameters
PERIOD_RANGE_MIN = 3
PERIOD_RANGE_MAX = 300
PRIMARY_SECONDARY_D_LEN_MIN_RATIO = 0.3
PRIMARY_SECONDARY_F_LEN_MAX_RATIO = 0.8
ALTERNATING_D_LEN_MIN_RATIO = 0.2
ALTERNATING_F_LEN_MIN_RATIO = 0.1

# -------------------------- Fixed Configuration --------------------------
# Font Settings (updated to match reference style)
plt.rcParams["font.family"] = ["Arial", "Helvetica", "Times New Roman"]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams["font.size"] = 18
plt.rcParams["axes.labelsize"] = 18
plt.rcParams["axes.titlesize"] = 20
plt.rcParams["legend.fontsize"] = 14
plt.rcParams["xtick.labelsize"] = 16
plt.rcParams["ytick.labelsize"] = 16

# Visualization Parameters (updated colors and sizes)
CELL_LABELS = ['x1(Dual-sensitive)', 'x2(F-only sensitive)',
               'x3(D-only sensitive)', 'x4(Dual-resistant)']
CELL_COLORS = ['b', 'g', 'r', 'm']
LIGHT_PURPLE = (176 / 255, 176 / 255, 255 / 255)
LIGHT_PINK = (255 / 255, 192 / 255, 192 / 255)
TERMINATION_COLOR = (1, 0, 0)
SURVIVAL_COLOR = (0, 0.6, 0)
FIG_WIDTH = 24  # Updated size
FIG_HEIGHT = 22  # Updated size

# Model Parameters
MODEL_PARAMS = {
    "R1": 0.027, "R2": 0.02100, "R3": 0.020, "R4": 0.015,
    "D1": 0.00100, "D2": 0.00100, "D3": 0.001, "D4": 0.001,
    "A1": 1.5, "A2": 1.2, "K": 1.5,
    "X0": np.array([0.65, 0.15, 0.1, 0.01])
}

# Strategy Configuration
STRATEGY_CONFIG = {
    "Binary Control": {
        "CONTROL_VALUES": [0.0, 1.0], "DOSE_ALPHA": {0.0: 0.0, 1.0: 1.0},
        "ACTION_SPACE": 4, "FILL_MODE": "decision_step",
        "D_REWARDS": {0.0: 0.08, 1.0: -0.16},
        "F_REWARDS": {0.0: 0.05, 1.0: -0.1}
    },
    "Ternary Control": {
        "CONTROL_VALUES": [0.0, 0.5, 1.0], "DOSE_ALPHA": {0.0: 0.0, 0.5: 0.6, 1.0: 1.0},
        "ACTION_SPACE": 9, "FILL_MODE": "decision_step",
        "D_REWARDS": {0.0: 0.08, 0.5: -0.08, 1.0: -0.16},
        "F_REWARDS": {0.0: 0.05, 0.5: -0.05, 1.0: -0.1}
    },
    "Quinary Control": {
        "CONTROL_VALUES": [0.0, 0.25, 0.5, 0.75, 1.0],
        "DOSE_ALPHA": {0.0: 0.0, 0.25: 0.3, 0.5: 0.6, 0.75: 0.8, 1.0: 1.0},
        "ACTION_SPACE": 25, "FILL_MODE": "decision_step",
        "D_REWARDS": {0.0: 0.08, 0.25: -0.04, 0.5: -0.08, 0.75: -0.12, 1.0: -0.16},
        "F_REWARDS": {0.0: 0.05, 0.25: -0.025, 0.5: -0.05, 0.75: -0.075, 1.0: -0.1}
    },
    "No Treatment": {
        "CONTROL_VALUES": [0.0], "DOSE_ALPHA": {0.0: 0.0},
        "ACTION_SPACE": 1, "FILL_MODE": "step"
    },
    "Maximum Tolerated Dose": {
        "CONTROL_VALUES": [1.0], "DOSE_ALPHA": {1.0: 1.0},
        "ACTION_SPACE": 1, "FILL_MODE": "step"
    },
    "AT50 Strategy": {
        "CONTROL_VALUES": [0.0, 1.0], "DOSE_ALPHA": {0.0: 0.0, 1.0: 1.0},
        "ACTION_SPACE": 4, "FILL_MODE": "step"
    },
    "Primary-Secondary Cycle": {
        "CONTROL_VALUES": [0.0, 1.0], "DOSE_ALPHA": {0.0: 0.0, 1.0: 1.0},
        "ACTION_SPACE": 4,
        "PERIOD_RANGE": (PERIOD_RANGE_MIN, PERIOD_RANGE_MAX),
        "D_LEN_MIN_RATIO": PRIMARY_SECONDARY_D_LEN_MIN_RATIO,
        "F_LEN_MAX_RATIO": PRIMARY_SECONDARY_F_LEN_MAX_RATIO,
        "FILL_MODE": "step"
    },
    "Alternating Cycle": {
        "CONTROL_VALUES": [0.0, 1.0], "DOSE_ALPHA": {0.0: 0.0, 1.0: 1.0},
        "ACTION_SPACE": 4,
        "PERIOD_RANGE": (PERIOD_RANGE_MIN, PERIOD_RANGE_MAX),
        "D_LEN_MIN_RATIO": ALTERNATING_D_LEN_MIN_RATIO,
        "F_LEN_MIN_RATIO": ALTERNATING_F_LEN_MIN_RATIO,
        "FILL_MODE": "step"
    }
}

BASE_PARAMS = {
    "TRAIN_EPISODES": TRAIN_EPISODES,
    "TARGET_UPDATE_FREQ": TARGET_UPDATE_FREQ,
    "BATCH_SIZE": BATCH_SIZE,
    "HIDDEN_SIZE": HIDDEN_SIZE,
    "MEMORY_SIZE": MEMORY_SIZE,
    "REWARD_BASE": REWARD_BASE,
    "THRESHOLD_PUNISH": THRESHOLD_PUNISH,
    "HIGH_RISK_MIN_N": HIGH_RISK_MIN_N,
    "HIGH_RISK_MAX_N": HIGH_RISK_MAX_N,
    "HIGH_RISK_MAX_PUNISH": HIGH_RISK_MAX_PUNISH,
    "SUCCESS_REWARD": SUCCESS_REWARD,
    "GAMMA": GAMMA,
    "EPSILON": EPSILON,
    "EPSILON_DECAY": EPSILON_DECAY,
    "EPSILON_MIN": EPSILON_MIN
}

STRATEGY_TO_LETTER = {
    "No Treatment": "A",
    "Alternating Cycle": "B",
    "Binary Control": "C",
    "Maximum Tolerated Dose": "D",
    "AT50 Strategy": "E",
    "Ternary Control": "F",
    "Primary-Secondary Cycle": "G",
    "Quinary Control": "I"
}


# -------------------------- Cancer Model Class --------------------------
class CancerModel:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x1, self.x2, self.x3, self.x4 = MODEL_PARAMS["X0"]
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

        r1, r2, r3, r4 = MODEL_PARAMS["R1"], MODEL_PARAMS["R2"], MODEL_PARAMS["R3"], MODEL_PARAMS["R4"]
        d1, d2, d3, d4 = MODEL_PARAMS["D1"], MODEL_PARAMS["D2"], MODEL_PARAMS["D3"], MODEL_PARAMS["D4"]
        a1, a2, k = MODEL_PARAMS["A1"], MODEL_PARAMS["A2"], MODEL_PARAMS["K"]
        dt = SOLVER_TIME_STEP

        dx1 = r1 * self.x1 * (1 - self.total / k) * (1 - a1 * d_drug - a2 * f_drug) - d1 * self.x1
        dx2 = r2 * self.x2 * (1 - self.total / k) * (1 - a2 * f_drug) - d2 * self.x2
        dx3 = r3 * self.x3 * (1 - self.total / k) * (1 - a1 * d_drug) - d3 * self.x3
        dx4 = r4 * self.x4 * (1 - self.total / k) - d4 * self.x4

        self.x1 = max(0, self.x1 + dx1 * dt)
        self.x2 = max(0, self.x2 + dx2 * dt)
        self.x3 = max(0, self.x3 + dx3 * dt)
        self.x4 = max(0, self.x4 + dx4 * dt)
        self.total = self.x1 + self.x2 + self.x3 + self.x4

        self.iteration += 1
        if self.total >= TERMINATION_THRESHOLD or self.iteration >= MAX_T:
            self.done = True

        return self.get_state()


# -------------------------- Cycle Strategy Optimizer --------------------------
class CycleStrategyOptimizer:
    def __init__(self):
        self.model = CancerModel()

    def search_primary_secondary_params(self):
        print(f"Searching primary-secondary strategy (period {PERIOD_RANGE_MIN}-{PERIOD_RANGE_MAX})...")
        best_termination_time = 0
        best_params = (3, 2, 1)
        min_period, max_period = PERIOD_RANGE_MIN, PERIOD_RANGE_MAX

        for period in range(min_period, max_period + 1):
            min_d_len = max(1, int(period * PRIMARY_SECONDARY_D_LEN_MIN_RATIO))
            max_d_len = period - 1
            if min_d_len >= max_d_len:
                continue

            for d_len in range(min_d_len, max_d_len + 1):
                max_f_len = max(1, int(d_len * PRIMARY_SECONDARY_F_LEN_MAX_RATIO))
                max_f_len = min(max_f_len, d_len)
                if max_f_len < 1:
                    continue

                for f_len in range(1, max_f_len + 1):
                    def strategy(state):
                        t_in_period = (state["solver_t"] % period) + 1
                        d = 1.0 if t_in_period <= d_len else 0.0
                        f = 1.0 if t_in_period <= f_len else 0.0
                        return d, f

                    self.model.reset()
                    trajectory = []
                    while not self.model.done:
                        state = self.model.get_state()
                        d_drug, f_drug = strategy(state)
                        trajectory.append(state)
                        self.model.step(d_drug, f_drug)

                    termination_time = trajectory[-1]["solver_t"]
                    if termination_time > best_termination_time:
                        best_termination_time = termination_time
                        best_params = (period, d_len, f_len)

        STRATEGY_CONFIG["Primary-Secondary Cycle"]["PERIOD"] = best_params[0]
        STRATEGY_CONFIG["Primary-Secondary Cycle"]["D_LEN"] = best_params[1]
        STRATEGY_CONFIG["Primary-Secondary Cycle"]["F_LEN"] = best_params[2]
        return best_params

    def search_alternating_params(self):
        print(f"Searching alternating strategy (period {PERIOD_RANGE_MIN}-{PERIOD_RANGE_MAX})...")
        best_termination_time = 0
        best_params = (3, 1, 1)
        min_period, max_period = PERIOD_RANGE_MIN, PERIOD_RANGE_MAX

        for period in range(min_period, max_period + 1):
            min_d_len = max(1, int(period * ALTERNATING_D_LEN_MIN_RATIO))
            max_d_len = period - 2
            if min_d_len >= max_d_len:
                continue

            for d_len in range(min_d_len, max_d_len + 1):
                remaining = period - d_len
                min_f_len = max(1, int(remaining * ALTERNATING_F_LEN_MIN_RATIO))
                max_f_len = remaining - 1
                if min_f_len >= max_f_len:
                    continue

                for f_len in range(min_f_len, max_f_len + 1):
                    def strategy(state):
                        t_in_period = (state["solver_t"] % period) + 1
                        d = 1.0 if t_in_period <= d_len else 0.0
                        f = 1.0 if (t_in_period > d_len and t_in_period <= d_len + f_len) else 0.0
                        return d, f

                    self.model.reset()
                    trajectory = []
                    while not self.model.done:
                        state = self.model.get_state()
                        d_drug, f_drug = strategy(state)
                        trajectory.append(state)
                        self.model.step(d_drug, f_drug)

                    termination_time = trajectory[-1]["solver_t"]
                    if termination_time > best_termination_time:
                        best_termination_time = termination_time
                        best_params = (period, d_len, f_len)

        STRATEGY_CONFIG["Alternating Cycle"]["PERIOD"] = best_params[0]
        STRATEGY_CONFIG["Alternating Cycle"]["D_LEN"] = best_params[1]
        STRATEGY_CONFIG["Alternating Cycle"]["F_LEN"] = best_params[2]
        return best_params


# -------------------------- RL Environment and Agent --------------------------
class DiffEqEnv:
    def __init__(self, strategy_name):
        self.strategy_name = strategy_name
        self.params = {**BASE_PARAMS, **STRATEGY_CONFIG[strategy_name]}

        self.decision_dt = DECISION_TIME_STEP
        self.solver_dt = SOLVER_TIME_STEP
        self.solver_steps_per_decision = int(self.decision_dt / self.solver_dt)

        self.r1, self.r2, self.r3, self.r4 = MODEL_PARAMS["R1"], MODEL_PARAMS["R2"], MODEL_PARAMS["R3"], MODEL_PARAMS[
            "R4"]
        self.d1, self.d2, self.d3, self.d4 = MODEL_PARAMS["D1"], MODEL_PARAMS["D2"], MODEL_PARAMS["D3"], MODEL_PARAMS[
            "D4"]
        self.a1, self.a2 = MODEL_PARAMS["A1"], MODEL_PARAMS["A2"]
        self.K = MODEL_PARAMS["K"]
        self.termination_threshold = TERMINATION_THRESHOLD
        self.x0 = MODEL_PARAMS["X0"]
        self.max_t = MAX_T

        self.control_values = self.params["CONTROL_VALUES"]
        self.n_control = len(self.control_values)
        self.action_space = type('obj', (object,), {'n': self.n_control ** 2})
        self.observation_space = type('obj', (object,), {'shape': (4,)})

        self.reset()

    def _calculate_dynamic_punish(self, N):
        if N < self.params["HIGH_RISK_MIN_N"]:
            return 0.0
        elif self.params["HIGH_RISK_MIN_N"] <= N < self.params["HIGH_RISK_MAX_N"]:
            punish_ratio = (N - self.params["HIGH_RISK_MIN_N"]) / (
                    self.params["HIGH_RISK_MAX_N"] - self.params["HIGH_RISK_MIN_N"])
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

        dydt = np.zeros(4)
        dydt[0] = self.r1 * x[0] * (1 - N / self.K) * (1 - self.a1 * D - self.a2 * F) - self.d1 * x[0]
        dydt[1] = self.r2 * x[1] * (1 - N / self.K) * (1 - self.a2 * F) - self.d2 * x[1]
        dydt[2] = self.r3 * x[2] * (1 - N / self.K) * (1 - self.a1 * D) - self.d3 * x[2]
        dydt[3] = self.r4 * x[3] * (1 - N / self.K) - self.d4 * x[3]

        self.x += dydt * self.solver_dt
        self.x = np.maximum(self.x, 0)
        self.t += self.solver_dt

        step_reward += self.params["REWARD_BASE"]
        step_reward += self.params["D_REWARDS"][D]
        step_reward += self.params["F_REWARDS"][F]
        step_reward += self._calculate_dynamic_punish(N)
        step_reward += (1 - x[0] - x[1] - x[2]) + 3 * (1 - x[3])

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
                "x1": current_x[0], "x2": current_x[1],
                "x3": current_x[2], "x4": current_x[3],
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
            "solver_step_records": solver_step_records
        }

        self.current_decision_iter += 1
        return current_state, total_reward, done, False, info

    def reset(self, seed=None, options=None):
        self.x = self.x0.copy()
        self.t = 0.0
        self.current_decision_iter = 0
        return torch.tensor(self.x, dtype=torch.float32), {}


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
            return 0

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


# -------------------------- Data Generation Functions --------------------------
def train_strategy(strategy_name):
    env = DiffEqEnv(strategy_name)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size, {**BASE_PARAMS, **STRATEGY_CONFIG[strategy_name]})

    rewards_history = []
    survival_time_history = []
    episode_trajectories = []

    for episode in range(TRAIN_EPISODES):
        state, _ = env.reset()
        total_reward = 0
        done = False
        full_solver_records = []
        decision_iteration = 0

        while not done:
            action = agent.act(state)
            next_state, reward, done, _, info = env.step(action)

            for solver_step in info['solver_step_records']:
                full_solver_records.append({
                    'episode': episode + 1,
                    'decision_iteration': decision_iteration, **solver_step,
                    'strategy': strategy_name
                })

            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            if decision_iteration % TARGET_UPDATE_FREQ == 0:
                agent.update_target()

            state = next_state
            total_reward += reward
            decision_iteration += 1

        agent.decay_epsilon()
        survival_time = env.t
        survival_time_history.append(survival_time)
        rewards_history.append(total_reward)
        episode_trajectories.append(full_solver_records)

        if (episode + 1) % 500 == 0:
            print(
                f"{strategy_name} - Episode {episode + 1}/{TRAIN_EPISODES}, Reward: {total_reward:.2f}, Survival: {survival_time:.0f}")

    max_reward_idx = np.argmax(rewards_history)
    traj_df = pd.DataFrame(episode_trajectories[max_reward_idx])
    reward_df = pd.DataFrame({
        "Episode": range(1, len(rewards_history) + 1),
        "Total Reward": rewards_history,
        "Survival Time": survival_time_history
    })

    return traj_df, reward_df


def generate_basic_strategy_data(strategy_name):
    model = CancerModel()
    traj = []
    d_drug, f_drug = 0.0, 0.0

    while not model.done:
        state = model.get_state()
        if strategy_name == "Maximum Tolerated Dose":
            d_drug, f_drug = 1.0, 1.0
        elif strategy_name == "AT50 Strategy":
            if state["N"] >= 1.0:
                d_drug, f_drug = 1.0, 1.0
            elif state["N"] < 0.5:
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


def generate_cycle_strategy_data(strategy_name, optimizer):
    if strategy_name == "Primary-Secondary Cycle":
        optimizer.search_primary_secondary_params()
    else:
        optimizer.search_alternating_params()

    model = CancerModel()
    traj = []
    period = STRATEGY_CONFIG[strategy_name]["PERIOD"]
    d_len = STRATEGY_CONFIG[strategy_name]["D_LEN"]
    f_len = STRATEGY_CONFIG[strategy_name]["F_LEN"]

    while not model.done:
        state = model.get_state()
        t_in_period = (state["solver_t"] % period) + 1

        if strategy_name == "Primary-Secondary Cycle":
            d_drug = 1.0 if t_in_period <= d_len else 0.0
            f_drug = 1.0 if t_in_period <= f_len else 0.0
        else:
            d_drug = 1.0 if t_in_period <= d_len else 0.0
            f_drug = 1.0 if (t_in_period > d_len and t_in_period <= d_len + f_len) else 0.0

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


# -------------------------- Visualization Functions --------------------------
def plot_single_strategy(ax, traj_df, strategy_name, label_letter, show_legend=True, right_y_axis=False):
    valid_mask = traj_df["solver_t"] <= PLOT_X_LIMIT
    valid_traj = traj_df[valid_mask].copy()
    times = valid_traj["solver_t"].values

    # Updated line styles and widths
    for i, cell_col in enumerate(["x1", "x2", "x3", "x4"]):
        ax.plot(times, valid_traj[cell_col], color=CELL_COLORS[i], linewidth=2.2, label=CELL_LABELS[i])

    ax.plot(times, valid_traj["N"], 'k-', linewidth=2.8, label='Total cells (N)')
    ax.axhline(y=TERMINATION_THRESHOLD, color='c', linestyle='--', linewidth=1.8)
    ax.fill_between(times, HIGH_RISK_MIN_N, TERMINATION_THRESHOLD, color='orange', alpha=0.2)

    actual_termination_t = traj_df["solver_t"].max()
    if actual_termination_t <= PLOT_X_LIMIT:
        ax.axvline(x=actual_termination_t, color=TERMINATION_COLOR, linestyle='--', linewidth=2.8)
        ax.text(min(actual_termination_t + 50, PLOT_X_LIMIT - 200), 1.4,
                f'Termination: {actual_termination_t:.0f}', color=TERMINATION_COLOR, fontsize=16, fontweight='bold')

    # Get dose transparency mapping from strategy configuration
    dose_alpha = STRATEGY_CONFIG[strategy_name]["DOSE_ALPHA"]

    # Plot drug administration markers - set transparency based on dose value
    unique_decisions = valid_traj.drop_duplicates(subset=["decision_iteration"])
    for _, dec in unique_decisions.iterrows():
        # D drug - set transparency based on dose value
        D = dec["D"]
        if D > 0:
            alpha = dose_alpha[D]
            start_t = dec["decision_start_t"]
            end_t = min(start_t + DECISION_TIME_STEP, actual_termination_t, PLOT_X_LIMIT)
            if end_t > start_t:
                ax.add_patch(Rectangle((start_t, 1.2), end_t - start_t, 0.15,
                                       facecolor=LIGHT_PURPLE, alpha=alpha, edgecolor='none'))

        # F drug - set transparency based on dose value
        F = dec["F"]
        if F > 0:
            alpha = dose_alpha[F]
            start_t = dec["decision_start_t"]
            end_t = min(start_t + DECISION_TIME_STEP, actual_termination_t, PLOT_X_LIMIT)
            if end_t > start_t:
                ax.add_patch(Rectangle((start_t, 1.35), end_t - start_t, 0.15,
                                       facecolor=LIGHT_PINK, alpha=alpha, edgecolor='none'))

    if show_legend:
        ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=LIGHT_PURPLE, label='D-drug'))
        ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=LIGHT_PINK, label='F-drug'))
        ax.legend(loc='upper right', fontsize=14, frameon=True, framealpha=0.9)

    # Add dose explanation for quinary control strategy
    if strategy_name == "Quinary Control":
        ax.text(0.6 * PLOT_X_LIMIT, 1.45, "Dose: 0.25<0.5<0.75<1.0",
                fontsize=16, bbox=dict(facecolor='white', alpha=0.8))

    # Updated title and labels
    ax.set_title(f'{strategy_name} (Actions: {STRATEGY_CONFIG[strategy_name]["ACTION_SPACE"]})', fontsize=20)
    ax.set_xlabel('Time', fontsize=18)

    # Right y-axis if needed
    if right_y_axis:
        ax.set_ylabel('Cell count', fontsize=18)
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()
    else:
        ax.set_ylabel('Cell count', fontsize=18)

    ax.set_xlim(0, PLOT_X_LIMIT)
    ax.set_ylim(0, 1.5)
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=1.0)

    # Updated label letter style
    ax.text(-0.05, 1.05, label_letter, transform=ax.transAxes, fontsize=44, fontweight='bold', ha='right', va='bottom')


def plot_strategy_metrics(ax, strategy_data, strategy_order, label_letter):
    metrics = []
    for strategy in strategy_order:
        if strategy in strategy_data:
            traj_df, reward_df = strategy_data[strategy]
            metrics.append({
                "strategy": strategy,
                "survival": reward_df["Survival Time"].iloc[-1],
                "total_d": traj_df["D"].sum() if "D" in traj_df.columns else 0,
                "total_f": traj_df["F"].sum() if "F" in traj_df.columns else 0
            })

    metrics_df = pd.DataFrame(metrics)
    if metrics_df.empty:
        return

    bar_width = 0.25
    index = np.arange(len(metrics_df))

    # Get letter labels corresponding to strategies
    x_labels = [STRATEGY_TO_LETTER.get(s, s[:2]) for s in metrics_df["strategy"]]

    # Right y-axis: survival time
    ax2 = ax.twinx()
    ax2.bar(index - bar_width, metrics_df["survival"], bar_width, label='Survival Time',
            color=SURVIVAL_COLOR, alpha=1.0, edgecolor='black', linewidth=1.0)
    ax2.set_ylim(0, 1600)
    ax2.set_ylabel('Survival time (time units)', fontsize=18, rotation=-90, labelpad=20)

    # Left y-axis: cumulative drug dose
    ax.bar(index, metrics_df["total_d"], bar_width, label='Cumulative D-drug',
           color=LIGHT_PURPLE, alpha=1.0, edgecolor='black', linewidth=1.0)
    ax.bar(index + bar_width, metrics_df["total_f"], bar_width, label='Cumulative F-drug',
           color=LIGHT_PINK, alpha=1.0, edgecolor='black', linewidth=1.0)
    ax.set_ylim(0, 1300)
    ax.set_ylabel('Cumulative drug dose', fontsize=18)

    # Set x-axis labels
    ax.set_xticks(index)
    ax.set_xticklabels(x_labels, fontsize=16)
    ax.set_xlabel('Strategy', fontsize=18)

    # Combine legends
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    ax.legend(handles2 + handles1,
              labels2 + labels1,
              loc='upper left', fontsize=14)

    ax.set_title('Strategy Comparison', fontsize=20)
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=1.0)

    # Label letter style
    ax.text(-0.05, 1.05, label_letter, transform=ax.transAxes, fontsize=44,
            fontweight='bold', ha='right', va='bottom')


def plot_survival_trend(ax, strategy_data, label_letter):
    # Updated plot styles
    for strategy in ["Binary Control", "Ternary Control", "Quinary Control"]:
        if strategy in strategy_data:
            _, reward_df = strategy_data[strategy]
            ax.plot(reward_df["Episode"], reward_df["Survival Time"], marker='o', markersize=7, linewidth=2.8,
                    label=strategy)

    ax.set_title('Survival Time During Training', fontsize=20)
    ax.set_xlabel('Training Episode', fontsize=18)
    ax.set_ylabel('Survival Time', fontsize=18)
    ax.legend(fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=1.0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Updated label letter style
    ax.text(-0.02, 1.05, label_letter, transform=ax.transAxes, fontsize=44, fontweight='bold', ha='right', va='bottom')


def plot_all_strategies(strategy_data):
    # Updated figure layout
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.3, wspace=0.25, left=0.08, right=0.92, top=0.94, bottom=0.06)

    axes = [
        fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]),
        fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1]), fig.add_subplot(gs[2, 2]),
        fig.add_subplot(gs[3, :])
    ]

    strategies = [
        "No Treatment", "Alternating Cycle", "Binary Control",
        "Maximum Tolerated Dose", "AT50 Strategy", "Ternary Control",
        "Primary-Secondary Cycle", None, "Quinary Control"
    ]
    label_letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

    for i in range(9):
        if i == 7:
            continue
        strategy = strategies[i]
        if strategy in strategy_data:
            traj_df, _ = strategy_data[strategy]
            # Set right_y_axis=True for Quinary Control (plot I)
            plot_single_strategy(axes[i], traj_df, strategy, label_letters[i],
                                 show_legend=(i == 0), right_y_axis=(strategy == "Quinary Control"))
        else:
            axes[i].set_title(f'{strategy} (No data)', fontsize=20)
            axes[i].text(-0.05, 1.05, label_letters[i], transform=axes[i].transAxes, fontsize=44, fontweight='bold',
                         ha='right', va='bottom')

    metrics_order = ["No Treatment", "Maximum Tolerated Dose", "Primary-Secondary Cycle",
                     "Alternating Cycle", "AT50 Strategy", "Binary Control",
                     "Ternary Control", "Quinary Control"]
    plot_strategy_metrics(axes[7], strategy_data, metrics_order, label_letters[7])
    plot_survival_trend(axes[9], strategy_data, label_letters[9])

    # Updated save parameters
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    save_path = os.path.join(current_dir, "Discrete Drug Dose Control.png")
    plt.savefig(save_path, dpi=300, format='png', bbox_inches='tight', pad_inches=0.3, facecolor='white')
    plt.close()
    print(f"Plot saved to: {save_path}")


# -------------------------- Main Function --------------------------
def main():
    print("Starting data generation...")
    strategy_data = {}
    optimizer = CycleStrategyOptimizer()

    # Basic strategies
    for strategy in ["No Treatment", "Maximum Tolerated Dose", "AT50 Strategy"]:
        print(f"Generating {strategy} data...")
        strategy_data[strategy] = generate_basic_strategy_data(strategy)

    # Cycle strategies
    for strategy in ["Primary-Secondary Cycle", "Alternating Cycle"]:
        print(f"Generating {strategy} data...")
        strategy_data[strategy] = generate_cycle_strategy_data(strategy, optimizer)

    # RL strategies
    for strategy in ["Binary Control", "Ternary Control", "Quinary Control"]:
        print(f"Training {strategy}...")
        strategy_data[strategy] = train_strategy(strategy)

    # Plot
    print("Generating plot...")
    plot_all_strategies(strategy_data)
    print("Done!")


if __name__ == "__main__":
    main()

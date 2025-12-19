import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec

# Font settings (optimized for English display)
plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams["figure.autolayout"] = False
# Increase default image DPI for better paper display quality
plt.rcParams['figure.dpi'] = 300  # Key: Increase DPI to 300 for sufficient pixel density
plt.rcParams['savefig.dpi'] = 300


class CancerModel:
    """Cancer Growth and Drug Control Model (Basic Strategies Only)"""

    def __init__(self, params=None):
        """Initialize model parameters"""
        # Default parameters (remove DRL-related parameters)
        self.params = params or {
            # Cell growth parameters
            'growth_rates': [0.027, 0.021, 0.020, 0.015],  # r1, r2, r3, r4
            'death_rates': [0.001, 0.001, 0.001, 0.001],  # d1, d2, d3, d4
            'initial_cells': [0.8595, 0.0021, 0.0024, 0.0015],  # x10, x20, x30, x40
            'carrying_capacity': 1.5,  # K
            'drug_effects': [1.5, 1.2],  # a1 (Drug D effect), a2 (Drug F effect)

            # Simulation parameters
            't_end': 2500,
            'dt': 1,
            'threshold': 1.2,  # Termination threshold
        }

        # Initialize time vector
        self.time = np.arange(0, self.params['t_end'] + self.params['dt'], self.params['dt'])

        # Initialize cell state
        self.reset()

        # Store simulation results
        self.results = {}

        # Precompute optimal parameters for cyclic strategies
        self.best_cycle_params = {
            'strategy4': None,  # Major-minor drug cycle strategy parameters
            'strategy5': None  # Alternating cycle strategy parameters
        }

    def reset(self):
        """Reset cell state to initial values"""
        self.x = np.array(self.params['initial_cells'], dtype=np.float32)
        self.total_cells = np.sum(self.x)
        return self.x.copy()

    def step(self, d_drug, f_drug):
        """Model one-step update"""
        r = self.params['growth_rates']
        d = self.params['death_rates']
        K = self.params['carrying_capacity']
        a1, a2 = self.params['drug_effects']
        total = self.total_cells

        # Calculate growth rates for each cell type
        dx = np.zeros(4)

        # x1: Sensitive to both D and F
        dx[0] = r[0] * self.x[0] * (1 - total / K) * (1 - a1 * d_drug - a2 * f_drug) - d[0] * self.x[0]

        # x2: Sensitive to F only
        dx[1] = r[1] * self.x[1] * (1 - total / K) * (1 - a2 * f_drug) - d[1] * self.x[1]

        # x3: Sensitive to D only
        dx[2] = r[2] * self.x[2] * (1 - total / K) * (1 - a1 * d_drug) - d[2] * self.x[2]

        # x4: Resistant to both drugs
        dx[3] = r[3] * self.x[3] * (1 - total / K) - d[3] * self.x[3]

        # Update cell counts (ensure non-negative)
        self.x = np.maximum(0, self.x + dx * self.params['dt'])
        self.total_cells = np.sum(self.x)

        return self.x.copy(), self.total_cells

    def simulate_strategy(self, strategy_name, strategy_func):
        """Simulate specified strategy"""
        # Reset model
        self.reset()

        # Initialize storage arrays
        num_steps = len(self.time)
        cells = np.zeros((num_steps, 4))
        total = np.zeros(num_steps)
        d_drugs = np.zeros(num_steps)
        f_drugs = np.zeros(num_steps)

        # Record initial state
        cells[0] = self.x
        total[0] = self.total_cells

        # Simulation loop
        stop_idx = num_steps
        for t_idx in range(1, num_steps):
            # Check termination condition
            if self.total_cells >= self.params['threshold'] and stop_idx == num_steps:
                stop_idx = t_idx

            # Get current state
            state = {
                'time': self.time[t_idx],
                'cells': self.x.copy(),
                'total': self.total_cells,
                'd_history': d_drugs[:t_idx],
                'f_history': f_drugs[:t_idx]
            }

            # Get drug doses from strategy
            d_drug, f_drug = strategy_func(t_idx, state)
            d_drugs[t_idx] = d_drug
            f_drugs[t_idx] = f_drug

            # Update model
            self.step(d_drug, f_drug)

            # Record state
            cells[t_idx] = self.x
            total[t_idx] = self.total_cells

        # Store results
        result = {
            'time': self.time[:stop_idx],
            'cells': cells[:stop_idx],
            'total': total[:stop_idx],
            'd_drugs': d_drugs[:stop_idx],
            'f_drugs': f_drugs[:stop_idx],
            'stop_time': self.time[stop_idx - 1] if stop_idx < num_steps else self.params['t_end']
        }

        self.results[strategy_name] = result
        return result

    def _search_strategy4_params(self):
        """Search optimal parameters for Strategy 4 (Major-minor drug cycle strategy)"""
        if self.best_cycle_params['strategy4'] is not None:
            return self.best_cycle_params['strategy4']

        best_period, best_d_len, best_f_len = 0, 0, 0
        best_end = 0
        r = self.params['growth_rates']
        d = self.params['death_rates']
        K = self.params['carrying_capacity']
        a1, a2 = self.params['drug_effects']
        x10, x20, x30, x40 = self.params['initial_cells']
        t_end = self.params['t_end']
        dt = self.params['dt']
        threshold = self.params['threshold']
        time = self.time

        # Search cycle parameters (4~20)
        print("Optimizing parameters for Strategy 4...")
        for period in range(4, 21):
            d_len_min = 3
            d_len_max = period - 2
            if d_len_min >= d_len_max:
                continue
            for d_len in range(d_len_min, d_len_max + 1):
                f_len_min = 2
                f_len_max = d_len - 1
                if f_len_min >= f_len_max:
                    continue
                for f_len in range(f_len_min, f_len_max + 1):
                    # Simulate current parameters
                    x1, x2, x3, x4 = x10, x20, x30, x40
                    current_N = x1 + x2 + x3 + x4
                    current_end = t_end
                    for step in range(len(time)):
                        if current_N >= threshold and current_end == t_end:
                            current_end = time[step]
                            break
                        # Cyclic drug administration logic
                        t_in_period = (step % period) + 1
                        D_val = 1 if t_in_period <= d_len else 0
                        F_val = 1 if t_in_period <= f_len else 0
                        # Update cell counts
                        dx1 = r[0] * x1 * (1 - current_N / K) * (1 - a1 * D_val - a2 * F_val) - d[0] * x1
                        dx2 = r[1] * x2 * (1 - current_N / K) * (1 - a2 * F_val) - d[1] * x2
                        dx3 = r[2] * x3 * (1 - current_N / K) * (1 - a1 * D_val) - d[2] * x3
                        dx4 = r[3] * x4 * (1 - current_N / K) - d[3] * x4
                        x1, x2, x3, x4 = max(0, x1 + dx1 * dt), max(0, x2 + dx2 * dt), max(0, x3 + dx3 * dt), max(0,
                                                                                                                  x4 + dx4 * dt)
                        current_N = x1 + x2 + x3 + x4
                    # Update optimal parameters
                    if current_end > best_end:
                        best_end = current_end
                        best_period, best_d_len, best_f_len = period, d_len, f_len

        self.best_cycle_params['strategy4'] = (best_period, best_d_len, best_f_len)
        print(f"Strategy 4 optimal parameters: Period={best_period}, D duration={best_d_len}, F duration={best_f_len}")
        return best_period, best_d_len, best_f_len

    def _search_strategy5_params(self):
        """Search optimal parameters for Strategy 5 (Alternating cycle strategy)"""
        if self.best_cycle_params['strategy5'] is not None:
            return self.best_cycle_params['strategy5']

        best_period, best_d_len, best_f_len = 0, 0, 0
        best_end = 0
        r = self.params['growth_rates']
        d = self.params['death_rates']
        K = self.params['carrying_capacity']
        a1, a2 = self.params['drug_effects']
        x10, x20, x30, x40 = self.params['initial_cells']
        t_end = self.params['t_end']
        dt = self.params['dt']
        threshold = self.params['threshold']
        time = self.time

        # Search cycle parameters (5~20)
        print("Optimizing parameters for Strategy 5...")
        for period in range(5, 21):
            d_len_min = 2
            d_len_max = period - 4
            if d_len_min > d_len_max:
                continue
            for d_len in range(d_len_min, d_len_max + 1):
                f_len = 2  # Fix F drug cycle duration to 2
                if d_len + f_len >= period:
                    continue
                # Simulate current parameters
                x1, x2, x3, x4 = x10, x20, x30, x40
                current_N = x1 + x2 + x3 + x4
                current_end = t_end
                for step in range(len(time)):
                    if current_N >= threshold and current_end == t_end:
                        current_end = time[step]
                        break
                    # Alternating drug administration logic
                    t_in_period = (step % period) + 1
                    D_val = 1 if t_in_period <= d_len else 0
                    F_val = 1 if (t_in_period > d_len and t_in_period <= d_len + f_len) else 0
                    # Update cell counts
                    dx1 = r[0] * x1 * (1 - current_N / K) * (1 - a1 * D_val - a2 * F_val) - d[0] * x1
                    dx2 = r[1] * x2 * (1 - current_N / K) * (1 - a2 * F_val) - d[1] * x2
                    dx3 = r[2] * x3 * (1 - current_N / K) * (1 - a1 * D_val) - d[2] * x3
                    dx4 = r[3] * x4 * (1 - current_N / K) - d[3] * x4
                    x1, x2, x3, x4 = max(0, x1 + dx1 * dt), max(0, x2 + dx2 * dt), max(0, x3 + dx3 * dt), max(0,
                                                                                                              x4 + dx4 * dt)
                    current_N = x1 + x2 + x3 + x4
                # Update optimal parameters
                if current_end > best_end:
                    best_end = current_end
                    best_period, best_d_len, best_f_len = period, d_len, f_len

        self.best_cycle_params['strategy5'] = (best_period, best_d_len, best_f_len)
        print(f"Strategy 5 optimal parameters: Period={best_period}, D duration={best_d_len}, F duration={best_f_len}")
        return best_period, best_d_len, best_f_len

    def plot_results(self):
        """Plot simulation results for first 6 strategies - Fix continuous drug administration filling gaps"""
        if not self.results:
            print("⚠️ No simulation results to plot")
            return

        # Keep only first 6 strategies (in order of addition)
        strategy_names = list(self.results.keys())[:6]
        num_strategies = len(strategy_names)

        # Key adjustment: Set canvas size to over 3x3 inches, ensure pixels ≥900×900 with DPI
        fig_width = 4  # inches
        fig_height = 4  # inches
        fig = plt.figure(figsize=(fig_width, fig_height))

        # Adjust vertical spacing to avoid overlapping titles and subplots
        gs = gridspec.GridSpec(num_strategies, 1, figure=fig, hspace=0.55)

        # Prepare legend and colors
        # Simplify legend text to reduce length
        cell_types = ['x1(Dual-sensitive)', 'x2(F-sensitive)', 'x3(D-sensitive)', 'x4(Dual-resistant)']
        colors = ['b', 'g', 'r', 'm', 'k']

        # Create drug legend elements (for combined legend)
        from matplotlib.lines import Line2D
        drug_legend_elements = [
            Line2D([0], [0], color='none', marker='s', markersize=6, markerfacecolor='r', alpha=0.4, label='Drug D'),
            Line2D([0], [0], color='none', marker='s', markersize=6, markerfacecolor='b', alpha=0.4, label='Drug F')
        ]

        for i, name in enumerate(strategy_names):
            result = self.results[name]
            ax = fig.add_subplot(gs[i])

            # Plot each cell type
            lines = []
            for j in range(4):
                line = ax.plot(result['time'], result['cells'][:, j],
                               color=colors[j], linewidth=1.0, label=cell_types[j] if i == 0 else "")[0]
                if i == 0:
                    lines.append(line)

            # Plot total cells
            total_line = ax.plot(result['time'], result['total'],
                                 color=colors[4], linewidth=1.2, label='Total cells' if i == 0 else "")[0]
            if i == 0:
                lines.append(total_line)

            # -------------------------- Fix start --------------------------
            # Optimize drug area plotting: Merge continuous drug administration periods to avoid gaps
            d_drugs = result['d_drugs']
            f_drugs = result['f_drugs']
            time_vec = result['time']

            # Plot Drug D (red fill: 1.2-1.35)
            if np.any(d_drugs > 0):
                # Find all time indices with drug administration
                d_indices = np.where(d_drugs > 0)[0]
                if len(d_indices) > 0:
                    # Merge consecutive index segments
                    d_segments = []
                    start_idx = d_indices[0]
                    for idx in d_indices[1:]:
                        if idx != d_indices[np.where(d_indices == idx)[0][0] - 1] + 1:
                            # End of consecutive segment
                            d_segments.append((start_idx, d_indices[np.where(d_indices == idx)[0][0] - 1]))
                            start_idx = idx
                    # Add last segment
                    d_segments.append((start_idx, d_indices[-1]))

                    # Plot each consecutive segment
                    for start, end in d_segments:
                        # Calculate rectangle start position and width (perfect alignment with time steps, no gaps)
                        rect_start = time_vec[start] - 0.5
                        rect_width = time_vec[end] - time_vec[start] + 1  # Ensure full time period coverage
                        ax.add_patch(Rectangle((rect_start, 1.2),
                                               rect_width, 0.15, facecolor='r', alpha=0.4, edgecolor='none'))

            # Plot Drug F (blue fill: 1.35-1.5)
            if np.any(f_drugs > 0):
                # Find all time indices with drug administration
                f_indices = np.where(f_drugs > 0)[0]
                if len(f_indices) > 0:
                    # Merge consecutive index segments
                    f_segments = []
                    start_idx = f_indices[0]
                    for idx in f_indices[1:]:
                        if idx != f_indices[np.where(f_indices == idx)[0][0] - 1] + 1:
                            # End of consecutive segment
                            f_segments.append((start_idx, f_indices[np.where(f_indices == idx)[0][0] - 1]))
                            start_idx = idx
                    # Add last segment
                    f_segments.append((start_idx, f_indices[-1]))

                    # Plot each consecutive segment
                    for start, end in f_segments:
                        rect_start = time_vec[start] - 0.5
                        rect_width = time_vec[end] - time_vec[start] + 1
                        ax.add_patch(Rectangle((rect_start, 1.35),
                                               rect_width, 0.15, facecolor='b', alpha=0.4, edgecolor='none'))
            # -------------------------- Fix end --------------------------

            # Plot termination line
            ax.axvline(x=result['stop_time'], color='r', linewidth=1.5, linestyle='--')

            # Set subplot properties
            # Key adjustment: Reduce title font size (9→7), shorten title text
            short_name = name.replace(" in Dual-Drug Framework", "").replace("Approximation of ", "Clinical ")
            ax.set_title(f'{short_name} (T={result["stop_time"]:.0f})', fontsize=7, pad=4)

            # Keep consistent y-axis range
            ax.set_ylim(0, 1.5)
            ax.set_yticks([0, 1, 1.5])
            # Key adjustment: Reduce y-axis tick label font (8→6)
            ax.set_yticklabels(['0', '1', '1.5'], fontsize=6)

            ax.set_xlim(0, 1500)  # X-axis display range 0-1500
            ax.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)
            # Key adjustment: Reduce x-axis tick label font (8→6)
            ax.tick_params(axis='x', labelsize=6)

            # Show x-axis label only for last subplot
            if i == num_strategies - 1:
                # Key adjustment: Reduce x-axis label font (9→7)
                ax.set_xlabel('Time', fontsize=7, labelpad=2)
            else:
                ax.set_xticklabels([])

            # Adjust legend position and size to ensure it doesn't exceed canvas
            if i == 0:
                all_legend_elements = lines + drug_legend_elements
                # Key adjustment: Further reduce legend font (6.5→5.5), increase columns to 3
                ax.legend(handles=all_legend_elements, loc='upper right', fontsize=5.5,
                          frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.1))

        # Global y-axis label - Key adjustment: Move left (x coordinate from 0.06 to 0.03) to avoid overlapping with subplots
        fig.text(0.03, 0.5, 'Cell Count', va='center', rotation='vertical', fontsize=7, ha='center')

        # Keep original margin settings
        plt.subplots_adjust(
            left=0.10,  # Left margin
            right=0.95,  # Right margin
            top=0.93,  # Top margin
            bottom=0.07,  # Bottom margin
            hspace=0.55  # Vertical spacing between subplots
        )

        # Save image
        plt.savefig('cancer_model_results.png', format='png', bbox_inches='tight', dpi=300)

        plt.show()


# Define first 6 control strategies
def create_strategies(model):
    """Create first 6 drug control strategies (Strategy 0-Strategy 5)"""
    strategies = {}

    # Strategy 0: No treatment
    def strategy_0(t_idx, state):
        return 0, 0

    strategies['Strategy 0: No Treatment'] = strategy_0

    # Strategy 1: Maximum Tolerated Dose (MTD)
    def strategy_1(t_idx, state):
        return 1, 1

    strategies['Strategy 1: Maximum Tolerated Dose'] = strategy_1

    # Strategy 2: Approximation of Clinical Strategy
    def strategy_2(t_idx, state):
        if t_idx == 0:
            return 1 if state['total'] > 1 else 0, 1 if state['total'] > 1 else 0
        prev_d = state['d_history'][-1] if len(state['d_history']) > 0 else 0
        if state['total'] >= 1:
            return 1, 1
        elif state['total'] < 0.05:
            return 0, 0
        else:
            return prev_d, prev_d

    strategies['Strategy 2: Approximation of Clinical Strategy'] = strategy_2

    # Strategy 3: Extension of AT50 Strategy in Dual-Drug Framework
    def strategy_3(t_idx, state):
        if t_idx == 0:
            return 1 if state['total'] > 1 else 0, 1 if state['total'] > 1 else 0
        prev_d = state['d_history'][-1] if len(state['d_history']) > 0 else 0
        if state['total'] >= 1:
            return 1, 1
        elif state['total'] < 0.5:
            return 0, 0
        else:
            return prev_d, prev_d

    strategies['Strategy 3: Extension of AT50 Strategy in Dual-Drug Framework'] = strategy_3

    # Strategy 4: Major-Minor Drug Cycle Strategy
    def strategy_4(t_idx, state):
        best_period, best_d_len, best_f_len = model._search_strategy4_params()
        t_in_period = (t_idx % best_period) + 1
        d_val = 1 if t_in_period <= best_d_len else 0
        f_val = 1 if t_in_period <= best_f_len else 0
        return d_val, f_val

    strategies['Strategy 4: Major-Minor Drug Cycle Strategy'] = strategy_4

    # Strategy 5: Alternating Cycle Strategy
    def strategy_5(t_idx, state):
        best_period, best_d_len, best_f_len = model._search_strategy5_params()
        t_in_period = (t_idx % best_period) + 1
        d_val = 1 if t_in_period <= best_d_len else 0
        f_val = 1 if (t_in_period > best_d_len and t_in_period <= best_d_len + best_f_len) else 0
        return d_val, f_val

    strategies['Strategy 5: Alternating Cycle Strategy'] = strategy_5

    return strategies


# Main function
def main():
    # Create model instance
    model = CancerModel()

    # Create first 6 strategies
    strategies = create_strategies(model)

    # Run simulations for each strategy
    for name, strategy in strategies.items():
        print(f"Running simulation: {name}")
        model.simulate_strategy(name, strategy)

    # Plot results
    model.plot_results()


if __name__ == "__main__":
    main()

**Control of Multi-Drug Cancer Models Based on Deep Reinforcement Learning Algorithms**

**一. Description**

This project primarily implements deep reinforcement learning (DRL) model training under three therapeutic environments and conducts simulated comparisons with several currently common control strategies. The results demonstrate that the cancer models controlled by DRL algorithms achieve superior survival benefits compared to the previous control strategies. Furthermore, optimization simulations under different therapeutic environments indicate that the algorithm-based control strategies can significantly mitigate the negative impacts brought by complex therapeutic environments while capturing positive effects to enhance strategy effectiveness.

Code 1 mainly realizes the comparison between the training and optimization results of DRL control under the conditions of binary, ternary, and quinary discrete drug dosage control actions, and several existing control strategies. It not only verifies the effectiveness of the algorithmic strategy but also confirms that the increase in discrete dosage actions yields a positive promotional effect.

Code 2 implements the comparison between the control optimization training results of the DRL algorithm under the condition of drug efficacy synergy and the classic adaptive therapy strategy (AT50) under parallel processing. The results show that the algorithmic strategy remains highly efficient in this therapeutic environment.

Code 3 implements the comparison between the control optimization results of the DRL algorithm under the condition of unidirectional collateral sensitivity and the classic adaptive therapy strategy (AT50) under parallel processing. Compared with traditional strategies, it exhibits significant advantages and captures the promotional behavioral patterns of unidirectional collateral sensitivity.

Code 4 primarily involves re-searching and simulating several previously studied strategies under the scenario where the initial drug-resistant cancer cell phenotype is assumed to be low in the cancer patient model parameters, so as to illustrate the effectiveness of the previous strategies.

**二. Dataset Information**

The dual-drug cancer treatment model employed in this project utilizes hypothetical virtual patient parameters, and thus no dataset loading or usage is involved. For readers seeking to refer to real clinical data samples, the dataset records of adaptive treatment for clinical prostate cancer under dual-drug parallel administration can be accessed via the URL link provided in Paper\[1].

**三. Code Information**

1\. General Modules of Deep Reinforcement Learning in Codes 1–3

The deep reinforcement learning (DRL) module consists of the following core components:

(1) Q Network Model (QNetwork)

•	Network Structure: Fully connected neural network with an input layer, three hidden layers (256→256→128), and an output layer.

•	Function: Fits the state-action value function (Q-value); takes a state vector as input and outputs Q-values for all actions.

•	Activation Function: ReLU for hidden layers; no activation function for the output layer.

(2) DQN Agent (DQNAgent)

•	Core Function: Implements the core logic of the DQN algorithm.

•	Key Components:

o	Main Q-Network (qnet): Updated in real time to select actions and compute current Q-values.

o	Target Q-Network (target\_qnet): Updated periodically to compute target Q-values, enhancing training stability.

o	Experience Replay Buffer (memory): Stores experience tuples (state, action, reward, next state, done flag) to break sample correlation.

o	Optimizer: Adam optimizer (learning rate = 1e-4).

•	Core Methods:

o	act(): Selects actions using the ε-greedy strategy.

o	remember(): Stores experiences in the replay buffer.

o	replay(): Samples mini-batch data from the buffer, computes TD errors, and updates the network.

o	update\_target(): Synchronizes parameters of the target network.

o	decay\_epsilon(): Decays the exploration rate ε.

(3) Reinforcement Learning Environment (DiffEqEnv)

•	Environment Feature: Tumor cell dynamic system based on differential equations.

•	State Space: 4-dimensional continuous space (quantities of four tumor cell types).

•	Action Space: Discrete space (4 actions corresponding to combined use of two drugs); changes under discrete dose control conditions.

•	Core Methods:

o	step(): Executes actions, advances system state, and calculates rewards.

o	reset(): Resets the environment state.

o	\_solver\_step(): Differential equation solving step to compute changes in cell quantities.

o	\_calculate\_dynamic\_punish(): Computes dynamic penalties based on total cell count.

(4) Training Pipeline (train\_single\_g1)

•	Training Loop: Iterative training over multiple episodes (set to 10,000 iterations).

•	Interaction Process: Agent interacts with the environment to collect experiences.

•	Network Updates: Periodically updates the target network and decays the exploration rate.

•	Metric Recording: Training metrics such as rewards and survival time.

(5) Key Hyperparameters

•	Discount Factor (GAMMA): 0.9999

•	Exploration Rate (EPSILON): Initial = 0.99, Decay Rate = 0.995, Minimum = 0.01

•	Experience Replay Buffer Size: 10,000

•	Batch Size (BATCH\_SIZE): 128

•	Target Network Update Frequency: Every 100 decision steps



2\. Specialized Components of Codes 1–3

(1) Code 1

Optimized for cancer models under discrete dose control, i.e., the action space of the DRL model is modified to simulate drug administration optimization with 4, 9, and 25 action spaces. Additionally, it performs optimized searches for primary-secondary strategies and cyclic strategies under the dual-drug treatment framework, and conducts parallel comparative simulations of several common single-drug strategies within the dual-drug architecture.

(2) Code 2

Integrates a drug synergy parameter control into the dual-drug cancer model, simulating the effects of the classic Adaptive Threshold Strategy (AT50) and DRL optimization. The AT50 strategy exhibits results opposite to the reinforcing effect of drug synergy, while DRL can partially exploit the promoting effect of this behavior.

(3) Code 3

Introduces the collateral sensitivity behavior mentioned in other studies and compares control effects under the AT50 strategy and DRL strategy. Overall, this promoting factor is not captured by the AT50 strategy, and the DRL algorithm only demonstrates partial promoting effects due to limited iterations and random processes.

\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

3\. Information on Code 4

In Code 1, we simulated two previously proposed dual-drug strategies and observed inferior performance compared to traditional control methods. Here, we correct the initial proportion of drug-resistant components in the cancer model to a lower value, aligning with the cancer environment state in the original literature. Simulated results from re-search demonstrate the effectiveness of these two strategies.

All information is derived from the source code.



**四. Implementation Steps**

1.Install the corresponding Python software version and required dependent libraries.

2\. After copying the standalone code into the software, you need to correct the file path of the output image to a locally existing folder.

3\. Method for Code Trial Operation：In Code 1, change the number of iterations of the reinforcement learning algorithm from 10,000 to 200 and adjust the cycle search range from 4–300 to 4–30, which allows you to quickly verify whether the code is executable; after the trial operation is successful, restore the corresponding parameters and proceed with the training to reproduce the results, and the procedure for Codes 2–3 is similar except that there is no cycle search comparison process involved, so there is no need to adjust cycle-related parameters.

4\. The code has no strict requirements for the running device, but a better-performing device will lead to faster result reproduction; as indicated in this paper, under the single-threaded condition of Code 1, 10,000 iterations take approximately 10 hours to complete.

**五. Requirements**

The dependent libraries for the reinforcement learning strategy optimization codes 1-3 are all as follows:

Python version: 3.7.1

numpy version: 1.21.6

pandas version: 1.3.5

matplotlib version: 3.5.3

torch version: 1.13.1+cpu

gymnasium version: 0.28.1

CUDA availability: False

random module: Built-in with Python (varies with Python version)

collections module: Built-in with Python (varies with Python version)

os module: Built-in with Python (varies with Python version)

subprocess module: Built-in with Python (varies with Python version)



code4:

NumPy Version: 1.21.6

Matplotlib Version: 3.5.3



**六. Methodology**

1\. Comparison of Treatment Strategies

Several common single-drug strategies under the single-drug framework were mentioned in Paper \[1]. We extended these strategies to a dual-drug cancer treatment model for simulation and comparison, following the clinical parallel multi-drug administration mode.

•	No treatment: D=F=0;

•	Maximum dose continuous treatment: D=F=1;

•	Adaptive treatment: If N>1, set D=F=1 until N<0.5; if N<0.5, set D=F=0 until N>1;

Simulation of Two Dual-Drug Cancer Control Strategies: Cyclic Strategy\[2] and Primary-Secondary Strategy\[3]

Due to differences between our dual-drug cancer model and the models in the original papers, as well as the lack of clear definitions of strategy control behaviors in those studies, we only performed optimal strategy search and simulation with a cycle length ranging from 3 to 300 based on basic control logic. Both strategies use fixed cycles for constraint:

•	The cyclic strategy supports sequential cycling of the two drugs in a non-parallel state with treatment holidays;

•	The primary-secondary strategy supports sequential cycling of parallel administration of the two drugs and treatment holidays.

These details can be observed in the figures of the original papers.

2\. Deep Reinforcement Learning Architecture

The deep reinforcement learning (DRL) architecture used in this study is mainly derived from the basic model in Paper\[1]. We integrated it with the dual-drug cancer model and corrected the reward function and environmental information under multi-drug conditions. Additionally, the original DRL model was a generalized model trained on patient populations, which requires high standards for clinical patient fitting and training equipment. In our work, we focus on a virtual patient cancer model. By introducing treatment environment factors specific to the multi-drug level, we realize DRL training and optimal strategy output under different factors.

3\. Introduction to Treatment Environment Behaviors

(1) Discrete drug doses: The prostate cancer treatment dataset accessed in Paper \[1] included multi-level drug dose control behaviors. We believe this behavior can greatly enhance the effectiveness of control strategies, so we introduced it into the dual-drug control architecture for analysis.

(2) Synergistic drug effects: Under multi-drug treatment, parallel administration inevitably leads to positive or negative impacts on drug efficacy. We aim to analyze this behavior in the dual-drug cancer model.

(3) Collateral sensitivity effect: Under multi-drug treatment, sustained pressure from one drug can induce cancer cells sensitive to that drug to develop resistance while enhancing their sensitivity to the other drug. In our model, this is simplified as the transition of cancer cell phenotypes sensitive to Drug A but resistant to Drug B to phenotypes resistant to Drug A but sensitive to Drug B under the pressure of Drug A. For more complex optimization studies on this behavior, refer to Paper\[4-5].



**七. Citations**

\[1]	Gallagher, K., Strobl, M. A. R., Park, D. S., Spoendlin, F. C., Gatenby, R. A., Maini, P. K., \& Anderson, A. R. A. (2024). Mathematical model-driven deep learning enables personalized adaptive therapy. Cancer Research, 84(8), 1929-1941.

\[2]	West, J., You, L., Zhang, J., Gatenby, R. A., Brown, J. S., Newton, P. K., \& Anderson, A. R. A. (2020). Towards multi-drug adaptive therapy. Cancer Research, 80(7), 1578–1589.

\[3]	West, J. B., Dinh, M. N., Brown, J. S., Zhang, J., Anderson, A. R., \& Gatenby, R. A. (2019). Multidrug cancer therapy in metastatic castrate-resistant prostate cancer: An evolution-based strategy. Clinical Cancer Research, 25(14), 4413-4421.

\[4]	Yoon, N., Vander Velde, R., Marusyk, A., \& Scott, J. G. (2018). Optimal therapy scheduling based on a pair of collaterally sensitive drugs. Bulletin of Mathematical Biology, 80(7), 1776-1809.

\[5]	Yoon, N., Krishnan, N., \& Scott, J. (2021). Theoretical modeling of collaterally sensitive drug cycles: shaping heterogeneity to allow adaptive therapy. Journal of Mathematical Biology, 83(5), 47.




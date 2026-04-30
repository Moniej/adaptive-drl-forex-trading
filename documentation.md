Adaptive Deep Reinforcement Learning for Forex Trading with Behavioral Modeling
Project mini documentation

This project is a research prototype I built for an intelligent forex trading system.

It is based on:

historical EUR/USD data
engineered technical and session-based features
a custom reinforcement learning trading environment
Deep Q-Network (DQN) and Proximal Policy Optimization (PPO) agents
a simple rule-based strategy used as a baseline
evaluation results and visualizations

The main idea was to test whether reinforcement learning agents can make better trading decisions than a basic handcrafted strategy in a simulated environment.

What I Tried to Achieve

The goal of the project was to:

build a working forex trading simulation
generate useful features from historical data
train reinforcement learning agents (DQN and PPO)
compare them with a normal rule-based strategy
include some form of behavioral/risk-aware reward system
What Is Already Implemented

So far, I have working implementations of:

data loading
feature engineering
baseline trading strategy
trading environment
DQN agent
PPO agent
training and evaluation pipeline
CSV result export
basic plots for comparison
a Terraform folder (for possible AWS deployment, not fully used yet)

So the main pipeline is complete and can run end-to-end.

Project Structure
adaptive deep reinforcement/
  data/
    raw/
    processed/
  results/
  src/
    agents/
    baseline/
    data/
    environment/
    evaluation/
    features/
  terraform/
  main.py

Key Parts of the System
Data

I load EUR/USD historical data, clean it, and convert timestamps properly before using it.

Feature Engineering

I created features such as:

returns (short-term)
moving averages
momentum
rolling highs/lows
volatility
session indicators

These are used as the input state for the agents.

Trading Environment

I built a custom environment where the agent can:

hold
buy
sell

Some things I included:

next-bar execution (to avoid lookahead bias)
transaction costs
tracking of balance and drawdown
reward shaping (penalties + small incentives)
Baseline Strategy

I implemented a simple rule-based strategy using:

moving averages
momentum direction
fixed stop-loss and take-profit

This is just to have something to compare the RL agents against.

RL Agents

I implemented two agents using PyTorch:

DQN

basic neural network
replay memory
epsilon-greedy exploration

PPO

actor-critic setup
clipped objective
advantage-based updates
Training and Evaluation

The training script:

splits the data into train/test
trains both agents
evaluates DQN, PPO, and the baseline
saves results to CSV
generates comparison plots
How the System Runs

The workflow is:

load raw data
generate features
create environment
train DQN and PPO
test all strategies
compare results
save outputs

Running main.py executes the full pipeline.

Outputs

The project generates:

CSV files with results for each strategy
comparison metrics
saved trained models
plots (equity curve, drawdown, etc.)

All outputs are stored in the results folder.

Behavioral Aspect

Instead of using actual behavioral data, I added behavior through the reward function:

penalties for losses
penalties for inactivity
penalties for high drawdown
small reward for consistency

This is meant to encourage more stable trading behavior.

Limitations

This is not a live trading system.

It is just a research prototype to test reinforcement learning in a forex setting.

Some parts (like hyperparameter tuning, execution realism, and deployment) are still basic.

Final Note

Overall, the project demonstrates a full pipeline:

data → features → environment → agents → training → evaluation

It is mainly for experimentation and can be improved further if needed.
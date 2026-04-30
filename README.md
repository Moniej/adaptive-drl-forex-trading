# Adaptive DRL Forex Trading

This repository contains my final year project:

 Adaptive Deep Reinforcement Learning for Forex Trading with Behavioral Modeling 

It is a research prototype that:

 loads and processes EUR/USD historical forex data
 engineers technical and sessionbased features
 trains DQN and PPO reinforcement learning agents
 compares them against a rulebased baseline strategy
 saves evaluation metrics and visualization plots

  Project Structure

text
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
  requirements.txt
  README.md
  PROJECT_DOCUMENTATION.md


  Requirements

 Python 3.11+ recommended
 Windows PowerShell or Command Prompt

Install dependencies with:

powershell
pip install r requirements.txt


  How to Run

From the project root:

powershell
python main.py dqnepisodes 1 ppoepisodes 1 maxrows 300


This is the recommended quick test run.

  Other Run Options

Medium experiment:

powershell
python main.py dqnepisodes 5 ppoepisodes 3 maxrows 5000


Fuller run:

powershell
python main.py dqnepisodes 20 ppoepisodes 10


  Outputs

After execution, results will be saved in:

 results/dqn_results.csv
 results/ppo_results.csv
 results/baseline_results.csv
 results/metrics/agent_comparison.csv
 results/plots/

  Documentation

Detailed documentation is available in:

 PROJECT_DOCUMENTATION.md

  Notes

 The project uses  PyTorch 
 It can run on CPU
 If PyTorch with CUDA is installed, it can also use NVIDIA GPU automatically
 This is a research prototype, not a production live trading system

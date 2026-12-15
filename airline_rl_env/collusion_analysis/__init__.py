"""Analysis pipeline measuring tacit collusion between independently-trained
PPO and DQN airline-pricing agents: payoff tables, benchmarks, baselines,
evaluation harness and slide figures. Reuses airline_env.py, ppo/common.py and
DQN/dqn_agent.py unchanged; writes everything under the top-level results/
directory, kept separate from output/ (the exploratory logger-based runs).
"""

import argparse

from src.agents.train import main as train_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the adaptive DRL forex trading training pipeline."
    )
    parser.add_argument("--dqn-episodes", type=int, default=20, help="Number of DQN training episodes.")
    parser.add_argument("--ppo-episodes", type=int, default=10, help="Number of PPO training episodes.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on the number of dataset rows for faster experiments.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train/test split ratio between 0 and 1.",
    )
    parser.add_argument(
        "--open-results",
        action="store_true",
        help="Open generated charts and comparison CSV automatically after the run finishes.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_main(
        dqn_episodes=args.dqn_episodes,
        ppo_episodes=args.ppo_episodes,
        max_rows=args.max_rows,
        train_ratio=args.train_ratio,
        open_results=args.open_results,
    )

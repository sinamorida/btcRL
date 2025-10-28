import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="BTC RL example CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train the agent")
    p_train.add_argument("--symbol", default="BTC-USD")
    p_train.add_argument("--interval", default="5m")
    p_train.add_argument("--days", type=int, default=40)
    p_train.add_argument("--episodes", type=int, default=10)

    p_eval = sub.add_parser("eval", help="Evaluate the agent")
    p_eval.add_argument("--symbol", default="BTC-USD")
    p_eval.add_argument("--interval", default="5m")
    p_eval.add_argument("--hours", type=int, default=48)

    args = parser.parse_args()

    if args.cmd == "train":
        from scripts.train import main as train_main

        sys.argv = [
            "train.py",
            "--symbol",
            args.symbol,
            "--interval",
            args.interval,
            "--days",
            str(args.days),
            "--episodes",
            str(args.episodes),
        ]
        train_main()
    elif args.cmd == "eval":
        from scripts.evaluate import main as eval_main

        sys.argv = [
            "evaluate.py",
            "--symbol",
            args.symbol,
            "--interval",
            args.interval,
            "--hours",
            str(args.hours),
        ]
        eval_main()


if __name__ == "__main__":
    main()
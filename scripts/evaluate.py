import argparse
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
import os

from btcrl.data import fetch_yahoo_forex_data, preprocess_data
from btcrl.env import CryptoEnv
from btcrl.agent import DQNAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC-USD")
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--hours", type=int, default=48)
    args = parser.parse_args()

    # Train a small agent inline for demonstration
    end_date = datetime.now() - timedelta(days=2)
    start_date = end_date - timedelta(days=2)
    train_df = fetch_yahoo_forex_data(
        args.symbol, args.interval, start=start_date.strftime("%Y-%m-%d"), end=end_date.strftime("%Y-%m-%d")
    )
    train_data, _ = preprocess_data(train_df)
    train_env = CryptoEnv(train_data)
    agent = DQNAgent(state_size=train_data.shape[1], action_size=3)

    for _ in range(5):
        state = train_env.reset()
        state = np.reshape(state, [1, train_env.data.shape[1]])
        for _ in range(train_env.max_steps):
            action = agent.act(state)
            next_state, reward, done, _ = train_env.step(action)
            next_state = np.reshape(next_state, [1, train_env.data.shape[1]])
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            if done:
                break
        agent.train(batch_size=32)

    # Evaluate on recent hours
    eval_start = (datetime.now() - timedelta(hours=args.hours)).strftime("%Y-%m-%d %H:%M")
    eval_end = datetime.now().strftime("%Y-%m-%d %H:%M")
    test_df = fetch_yahoo_forex_data(args.symbol, interval=args.interval, start=eval_start, end=eval_end)
    test_data, _ = preprocess_data(test_df)
    test_env = CryptoEnv(test_data)

    state = test_env.reset()
    state = np.reshape(state, [1, test_env.data.shape[1]])
    predicted_actions = []
    actual_prices = []

    for idx in range(test_env.max_steps):
        action = agent.act(state)
        next_state, reward, done, _ = test_env.step(action)
        next_state = np.reshape(next_state, [1, test_env.data.shape[1]])
        state = next_state
        predicted_actions.append(action)
        actual_prices.append(test_data[idx, 0])

    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(14, 6))
    plt.plot(actual_prices, label="Actual Price", color="blue")
    buy_signals = [i for i, a in enumerate(predicted_actions) if a == 1]
    sell_signals = [i for i, a in enumerate(predicted_actions) if a == 2]
    plt.scatter(buy_signals, [actual_prices[i] for i in buy_signals], marker="^", color="green", label="Buy", alpha=1)
    plt.scatter(sell_signals, [actual_prices[i] for i in sell_signals], marker="v", color="red", label="Sell", alpha=1)
    plt.title("BTC Price vs Predicted Buy/Sell Signals")
    plt.xlabel("Time (Minutes)")
    plt.ylabel("BTC Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/evaluate_signals.png", dpi=150)


if __name__ == "__main__":
    main()



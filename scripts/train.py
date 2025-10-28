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
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    end_date = datetime.now() - timedelta(days=2)
    start_date = end_date - timedelta(days=args.days)

    df = fetch_yahoo_forex_data(
        args.symbol, args.interval, start=start_date.strftime("%Y-%m-%d"), end=end_date.strftime("%Y-%m-%d")
    )
    data, _ = preprocess_data(df)
    env = CryptoEnv(data)
    agent = DQNAgent(state_size=data.shape[1], action_size=3)

    rewards = []
    for _ in range(args.episodes):
        state = env.reset()
        state = np.reshape(state, [1, env.data.shape[1]])
        total_reward = 0
        for _ in range(env.max_steps):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            next_state = np.reshape(next_state, [1, env.data.shape[1]])
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break
        agent.train(batch_size=args.batch_size)
        rewards.append(total_reward)

    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(rewards, label="Episode Reward")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training Rewards")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/training_rewards.png", dpi=150)


if __name__ == "__main__":
    main()



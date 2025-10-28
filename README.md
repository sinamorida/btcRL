## BTC RL - Bitcoin Price RL Example

This repository contains a minimal example of using Reinforcement Learning (DQN) to learn buy/sell actions on BTC-USD price data fetched from Yahoo Finance.

### Project Structure

- `btcrl/`: Python package with core modules
  - `data.py`: data fetching and preprocessing
  - `env.py`: `CryptoEnv` OpenAI Gym-style environment
  - `agent.py`: simple DQN agent using TensorFlow/Keras
- `scripts/`:
  - `train.py`: trains the agent and saves rewards plot
  - `evaluate.py`: runs the trained agent for a short period and saves plot
- `code.py`: simple CLI entry for quick train/eval
- `requirements.txt`: pinned dependencies
- `.gitignore`: common Python ignores

### Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train
python scripts/train.py --symbol BTC-USD --interval 5m --days 40 --episodes 10

# Evaluate (uses freshly trained in-memory agent within the same run)
python scripts/evaluate.py --symbol BTC-USD --interval 5m --hours 48

# Or use the quick CLI
python code.py train --symbol BTC-USD --interval 5m --days 40 --episodes 10
python code.py eval --symbol BTC-USD --interval 5m --hours 48
```

### Notes

- This is an educational example; it does not represent profitable trading advice.
- Yahoo Finance rate limits and data availability can vary.
- TensorFlow can be heavy; a CPU install is fine for this small network.



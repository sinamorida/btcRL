import gym
import numpy as np


class CryptoEnv(gym.Env):
    def __init__(self, data: np.ndarray):
        super(CryptoEnv, self).__init__()
        self.data = data
        self.current_step = 0
        self.cash = 10000
        self.position = 0
        self.max_steps = len(data) - 1
        self.done = False

    def reset(self):
        self.current_step = 0
        self.cash = 10000
        self.position = 0
        self.done = False
        return self._next_observation()

    def _next_observation(self):
        return self.data[self.current_step]

    def step(self, action: int):
        current_price = self.data[self.current_step][0]
        reward = 0
        if action == 1:
            if self.position == 0:
                self.position = 1
                self.entry_price = current_price
        elif action == 2:
            if self.position == 1:
                reward = (current_price - self.entry_price) * 1000
                self.cash += reward
                self.position = 0
        self.current_step += 1
        if self.current_step >= self.max_steps:
            self.done = True
        return self._next_observation(), reward, self.done, {}



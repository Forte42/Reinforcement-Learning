import gymnasium as gym
class RandomAgent:# gonna start with a random agent
    def __init__(self):
        self.env = gym.make('CartPole-v1')
    def play(self, episodes=1):
        self.trewards = list()
        for e in range(episodes):
            self.env.reset()
            for step in range(1, 100):
                a = self.env.action_space.sample()
                state, reward, done, trunc, info = self.env.step(a)
                if done:
                    self.trewards.append(step)
                    break
#DQL time
import os
import random
import warnings
import numpy as np
# import tensorflow as tf --This bit of code is now deprecated, keras comes with tensor flow
# from tensorflow import keras
# from collections import deque
# from keras.layers import Dense
# from keras.models import Sequential
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

warnings.simplefilter('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONHASHSEED'] = '0'

from tensorflow.python.framework.ops import disable_eager_execution
disable_eager_execution()

opt = keras.optimizers.legacy.Adam(learning_rate=0.0001)

random.seed(100)
tf.random.set_seed(100)
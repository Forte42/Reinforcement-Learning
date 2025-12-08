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
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
from collections import deque
# import tensorflow as tf --This bit of code is now deprecated, keras comes with tensor flow
# from tensorflow import keras
# from keras.layers import Dense
# from keras.models import Sequential
warnings.simplefilter('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONHASHSEED'] = '0'

from tensorflow.python.framework.ops import disable_eager_execution
disable_eager_execution()

opt = keras.optimizers.legacy.Adam(learning_rate=0.0001)

random.seed(100)
tf.random.set_seed(100)

class DQLAgent:
    def __init__(self):
        self.epsilon = 1.0
        self.epsilon_decay = 0.9975
        self.epsilon_min = 0.1
        self.memory = deque(maxlen=2000)
        self.batch_size = 32
        self.gamma = 0.9
        self.trewards = list()
        self.max_treward = 0
        self._create_model()
        self.env = gym.make('CartPole-v1')
    def _create_model(self):
        self.model = Sequential() #Type of DNN
        self.model.add(Dense(24, activation='relu', input_dim=4)) #First layer, RELU = forwards input if positive, input_dim = "input dimensions"
        self.model.add(Dense(24, activation='relu'))
        self.model.add(Dense(2, activation='linear')) #Output layer, Linear just feeds it straight through
        self.model.compile(loss='mse', optimizer=opt) #Mean squared error is the loss function, defines 'how it learns', optimizer=opt unknown for now
    def act(self, state):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        return np.argmax(self.model.predict(state)[0])
    def replay(self): #Just did this, start here for review
        batch = random.sample(self.memory, self.batch_size)
        for state, action, next_state, reward, done in batch:
            if not done:
                reward += self.gamma * np.amax(
                    self.model.predict(next_state)[0]
                    )
            target = self.model.predict(state)
            target[0, action] = reward
            self.model.fit(state, target, epochs=2, verbose=False)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

import os
import random
import numpy as np
import gymnasium as gym
from collections import deque
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

# Config
env = gym.make("CartPole-v1")
M = 500
T = 210
batch_size = 24

# DQN Class
class DQN:
    def __init__(self, states, actions, alpha, gamma, epsilon, epsilon_min, epsilon_decay):
        self.gamma = gamma
        self.memory = deque([], maxlen=2500)
        self.nS = states
        self.nA = actions
        self.alpha = alpha
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.model = self.build_model()
        self.loss = []

    def build_model(self):
        model = models.Sequential([
            layers.Dense(24, activation='relu', input_dim=self.nS),
            layers.Dense(24, activation='relu'),
            layers.Dense(self.nA, activation='linear')
        ])
        model.compile(optimizer=Adam(learning_rate=self.alpha), loss='mse')
        return model

    def epsilon_greedy(self, state):
        if random.random() <= self.epsilon:
            return env.action_space.sample()
        else:
            action_values = self.model.predict(state)[0]
            return np.argmax(action_values)

    def store(self, state, action, reward, next_state, terminated, truncated):
        self.memory.append((state, action, reward, next_state, terminated, truncated))

    def train(self):
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)

        st_list = []
        nst_list = []

        for experience in minibatch:
            state, action, reward, next_state, terminated, truncated = experience
            st_list.append(state)
            nst_list.append(next_state)

        st = np.array(st_list)
        nst = np.array(nst_list)

        st_predict = self.model.predict(st)
        nst_predict = self.model.predict(nst)

        x = []
        y = []

        for idx, (state, action, reward, next_state, terminated, truncated) in enumerate(minibatch):
            target = reward
            if not (terminated or truncated):
                target += self.gamma * np.amax(nst_predict[idx])
            target_f = st_predict[idx]
            target_f[action] = target
            x.append(state)
            y.append(target_f)

        x = np.array(x)
        y = np.array(y)

        hist = self.model.fit(x, y, epochs=1, verbose=0)
        self.loss.append(hist.history['loss'][0])

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# Initialize DQN
nS = env.observation_space.shape[0]
nA = env.action_space.n
dqn = DQN(nS, nA, alpha=0.001, gamma=0.95, epsilon=1.0, epsilon_min=0.001, epsilon_decay=0.995)

# Training Loop
for episode in range(M):
    state, info = env.reset()
    state = np.reshape(state, (dqn.nS,))
    total_reward = 0

    for t in range(T):
        action = dqn.epsilon_greedy(np.reshape(state, (1, dqn.nS)))
        next_state, reward, terminated, truncated, _ = env.step(action)
        next_state = np.reshape(next_state, (dqn.nS,))

        total_reward += reward
        dqn.store(state, action, reward, next_state, terminated, truncated)

        if len(dqn.memory) > batch_size:
            dqn.train()

        state = next_state

        if terminated or truncated:
            print(f'Episode: {episode}, Score: {total_reward}, Epsilon: {dqn.epsilon:.4f}')
            break
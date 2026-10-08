"""
agent.py
--------
Yılan oyununu oynamayı öğrenen Derin Q-Öğrenme (Deep Q-Learning / DQN)
ajanı. Algoritmanın tamamı (durum çıkarımı, epsilon-greedy keşif,
deneyim tekrar belleği / experience replay, hedef ağ / target network,
Bellman güncellemesi) burada elle yazılmıştır. Sinir ağının kendisi
neural_network.py içinde, yine sıfırdan (sadece NumPy ile) yazılmıştır.

Kısaca DQN mantığı:
  1. Yılan, oyunun o anki "durumunu" (state) algılar (11 sayılık vektör).
  2. Sinir ağı bu duruma bakarak 3 hareketin (düz/sağ/sol) her biri için
     bir "Q değeri" (o hareketin beklenen gelecekteki toplam ödülü) tahmin
     eder.
  3. Ajan ya rastgele bir hareket dener (keşif / exploration) ya da en
     yüksek Q değerine sahip hareketi seçer (sömürü / exploitation).
     Eğitimin başında çok keşfeder, ilerledikçe giderek daha az.
  4. Yaşadığı her deneyimi (durum, hareket, ödül, sonraki durum, bitti mi)
     bir hafızaya kaydeder.
  5. Zaman zaman bu hafızadan rastgele bir grup (batch) deneyim çekip,
     Bellman denklemi ile "olması gereken" Q değerlerini hesaplar ve
     sinir ağını bu hedefe yaklaşacak şekilde eğitir (geri yayılım).
"""

from __future__ import annotations
import random
from collections import deque
import numpy as np

from game import Direction, Point, BLOCK_SIZE
from neural_network import NeuralNetwork

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LEARNING_RATE = 0.001
GAMMA = 0.9              # gelecekteki ödüllerin bugünkü değeri (indirim oranı)
EPSILON_START = 1.0
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.995     # her oyundan sonra epsilon *= EPSILON_DECAY
TARGET_UPDATE_EVERY = 15  # kaç oyunda bir hedef ağ güncellensin


class DQNAgent:
    def __init__(self, hidden_sizes=(256, 256)):
        self.n_games = 0
        self.epsilon = EPSILON_START
        self.memory = deque(maxlen=MAX_MEMORY)

        layer_sizes = [11, *hidden_sizes, 3]
        self.model = NeuralNetwork(layer_sizes, lr=LEARNING_RATE)
        self.target_model = NeuralNetwork(layer_sizes, lr=LEARNING_RATE)
        self._sync_target_network()

    # ------------------------------------------------------------------
    def _sync_target_network(self):
        """Ana ağın ağırlıklarını hedef ağa kopyala (DQN'in stabilitesi için)."""
        for src, dst in zip(self.model.layers, self.target_model.layers):
            dst.W = src.W.copy()
            dst.b = src.b.copy()

    # ------------------------------------------------------------------
    def get_state(self, game) -> np.ndarray:
        """
        Oyunun ham pikselleri yerine, öğrenmeyi çok kolaylaştıran 11
        özellikli bir durum vektörü çıkarıyoruz:
          [0-2]  tehlike: düz / sağ / sol yönde bir adım sonra ölüm var mı
          [3-6]  şu anki hareket yönü (one-hot: sol, sağ, yukarı, aşağı)
          [7-10] yem, kafaya göre nerede (sol, sağ, yukarı, aşağı)
        """
        head = game.snake[0]
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Tehlike düz ileride
            (dir_r and game.is_collision(point_r)) or
            (dir_l and game.is_collision(point_l)) or
            (dir_u and game.is_collision(point_u)) or
            (dir_d and game.is_collision(point_d)),

            # Tehlike sağda
            (dir_u and game.is_collision(point_r)) or
            (dir_d and game.is_collision(point_l)) or
            (dir_l and game.is_collision(point_u)) or
            (dir_r and game.is_collision(point_d)),

            # Tehlike solda
            (dir_d and game.is_collision(point_r)) or
            (dir_u and game.is_collision(point_l)) or
            (dir_r and game.is_collision(point_u)) or
            (dir_l and game.is_collision(point_d)),

            # Hareket yönü
            dir_l, dir_r, dir_u, dir_d,

            # Yemin konumu
            game.food.x < game.head.x,   # yem solda
            game.food.x > game.head.x,   # yem sağda
            game.food.y < game.head.y,   # yem yukarıda
            game.food.y > game.head.y,   # yem aşağıda
        ]
        return np.array(state, dtype=np.float64)

    # ------------------------------------------------------------------
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # ------------------------------------------------------------------
    def _learn_batch(self, batch):
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch], dtype=np.float64)
        next_states = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=np.float64)

        # Şu anki ağın tahminleri (eğitim hedefinin temeli)
        q_pred = self.model.predict(states)                  # (N, 3)
        # Hedef ağdan sonraki durumun en iyi Q değeri (DQN'in kalbi:
        # hedefleri hesaplarken AYRI bir ağ kullanmak eğitimi kararlı kılar)
        q_next = self.target_model.predict(next_states)      # (N, 3)
        max_next_q = np.max(q_next, axis=1)                  # (N,)

        # Bellman denklemi: Q(s,a) <- r                      (bittiyse)
        #                   Q(s,a) <- r + gamma * max(Q(s')) (bitmediyse)
        targets = q_pred.copy()
        action_idx = np.argmax(actions, axis=1)
        bellman = rewards + GAMMA * max_next_q * (1.0 - dones)
        targets[np.arange(len(batch)), action_idx] = bellman

        loss = self.model.train_step(states, targets)
        return loss

    def train_short_memory(self, state, action, reward, next_state, done):
        """Her adımdan hemen sonra tek örnekle hızlı bir öğrenme adımı."""
        self._learn_batch([(state, action, reward, next_state, done)])

    def train_long_memory(self):
        """Hafızadan rastgele büyük bir grup (batch) çekip toplu eğit."""
        if len(self.memory) == 0:
            return None
        if len(self.memory) > BATCH_SIZE:
            batch = random.sample(self.memory, BATCH_SIZE)
        else:
            batch = list(self.memory)
        return self._learn_batch(batch)

    # ------------------------------------------------------------------
    def get_action(self, state, explore=True):
        """Epsilon-greedy hareket seçimi. explore=False -> her zaman en iyisi (izleme modu)."""
        action = [0, 0, 0]
        if explore and random.random() < self.epsilon:
            move = random.randint(0, 2)
        else:
            q_values = self.model.predict(state.reshape(1, -1))
            move = int(np.argmax(q_values[0]))
        action[move] = 1
        return action

    def end_game_update(self):
        """Bir oyun (episode) bittiğinde çağrılır: epsilon azalt, gerekirse hedef ağı senkronla."""
        self.n_games += 1
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)
        if self.n_games % TARGET_UPDATE_EVERY == 0:
            self._sync_target_network()

    # ------------------------------------------------------------------
    def save(self, path="model/model.npz"):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)

    def load(self, path="model/model.npz"):
        self.model.load(path)
        self._sync_target_network()


"""
trainer.py
----------
Eğitim (train) ve izleme (watch) döngülerini içerir.

train():  Ajanı sıfırdan (ya da kaldığı yerden) eğitir. Her adımda kısa
          hafıza eğitimi, her oyun sonunda uzun hafıza (deneyim tekrarı)
          eğitimi yapılır. En iyi skor kırıldıkça model diske kaydedilir,
          böylece 'watch' modu en güçlü modeli oynatabilir.

watch():  Diskten eğitilmiş bir modeli yükleyip, hiç keşif yapmadan
          (epsilon=0) sadece öğrendiklerini kullanarak oynamasını izletir.
"""

import os
import json
import time

from game import SnakeGame
from agent import DQNAgent
import helper

MODEL_DIR = "model"
BEST_PATH = os.path.join(MODEL_DIR, "best_model.npz")
LAST_PATH = os.path.join(MODEL_DIR, "last_model.npz")
STATE_PATH = os.path.join(MODEL_DIR, "train_state.json")


def _save_state(path, n_games, epsilon, record):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"n_games": n_games, "epsilon": epsilon, "record": record}, f)


def _load_state(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train(render=True, speed=80, episodes=None, plot_live=True, resume=True):
    game = SnakeGame(render=render, human=False, speed=speed)
    agent = DQNAgent()

    record = 0
    if resume and os.path.exists(LAST_PATH):
        try:
            agent.load(LAST_PATH)
            state = _load_state(STATE_PATH)
            if state:
                # Ağırlıklarla BİRLİKTE epsilon/oyun sayısını/rekoru da geri
                # yüklemek şart: aksi halde her yeniden başlatmada epsilon
                # 1.0'a (tam rastgele keşif) sıfırlanır ve zaten öğrenilmiş
                # ağırlıkların üzerine bir süre gürültülü güncellemeler
                # yazılır; ayrıca rekor sıfırlanırsa 'en iyi model' daha
                # kötü bir modelle yanlışlıkla ezilebilir.
                agent.n_games = state.get("n_games", 0)
                agent.epsilon = state.get("epsilon", agent.epsilon)
                record = state.get("record", 0)
            print(
                f"[i] Önceki eğitim durumu yüklendi ({LAST_PATH}). "
                f"Kaldığı yerden devam ediliyor (oyun {agent.n_games}, epsilon {agent.epsilon:.3f}, rekor {record})."
            )
        except Exception as e:
            print(f"[!] Model yüklenemedi, sıfırdan başlanıyor ({e})")

    scores = []
    mean_scores = []
    total_score = 0
    start_time = time.time()

    print("Eğitim başlıyor... Pencereyi kapatmak veya Ctrl+C eğitimi güvenle durdurur (model kaydedilir).")

    try:
        while episodes is None or agent.n_games < episodes:
            state_old = agent.get_state(game)
            action = agent.get_action(state_old, explore=True)
            reward, done, score = game.play_step(action)
            state_new = agent.get_state(game)

            # Anlık (kısa) öğrenme: her adımda hemen geri bildirim al
            agent.train_short_memory(state_old, action, reward, state_new, done)
            agent.remember(state_old, action, reward, state_new, done)

            elapsed = time.time() - start_time
            game.hud_info = {
                "OYUN": agent.n_games,
                "REKOR": record,
                "EPSILON": f"{agent.epsilon:.2f}",
                "SURE": f"{int(elapsed)}s",
            }

            if done:
                game.reset()
                agent.end_game_update()
                # Deneyim tekrarından (experience replay) toplu öğrenme
                agent.train_long_memory()

                if score > record:
                    record = score
                    agent.save(BEST_PATH)

                if agent.n_games % 10 == 0:
                    agent.save(LAST_PATH)
                    _save_state(STATE_PATH, agent.n_games, agent.epsilon, record)

                scores.append(score)
                total_score += score
                mean_scores.append(total_score / len(scores))

                print(
                    f"Oyun {agent.n_games:5d} | Skor {score:3d} | Rekor {record:3d} "
                    f"| Epsilon {agent.epsilon:.3f} | Ort.Skor(son) {mean_scores[-1]:.2f}"
                )

                if plot_live and agent.n_games % 5 == 0:
                    helper.plot(scores, mean_scores)

    except (KeyboardInterrupt, SystemExit):
        print("\n[i] Eğitim durduruldu. Son durum kaydediliyor...")
    finally:
        agent.save(LAST_PATH)
        _save_state(STATE_PATH, agent.n_games, agent.epsilon, record)
        print(f"[i] Kaydedildi -> {LAST_PATH} (en iyi skor: {record})")


def watch(speed=20, model_path=None):
    path = model_path or (BEST_PATH if os.path.exists(BEST_PATH) else LAST_PATH)
    if not os.path.exists(path):
        print("[!] Eğitilmiş bir model bulunamadı. Önce şunu çalıştırın:  python main.py train")
        return

    game = SnakeGame(render=True, human=False, speed=speed)
    agent = DQNAgent()
    agent.load(path)
    print(f"[i] Model yüklendi: {path}")
    print("Yapay zeka artık kendi başına oynuyor (kapatmak için pencereyi kapatın veya Ctrl+C).")

    record = 0
    games = 0
    try:
        while True:
            state = agent.get_state(game)
            action = agent.get_action(state, explore=False)
            reward, done, score = game.play_step(action)
            game.hud_info = {"MOD": "YAPAY ZEKA", "OYUN": games, "REKOR": record}
            if done:
                games += 1
                record = max(record, score)
                print(f"Oyun {games} bitti. Skor: {score} | En iyi: {record}")
                game.reset()
    except (KeyboardInterrupt, SystemExit):
        print("\n[i] İzleme durduruldu.")

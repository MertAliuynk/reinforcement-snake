# Yılan - Pekiştirmeli Öğrenme (Reinforcement Learning) Projesi

Kendi kendine oynamayı öğrenen bir Yılan oyunu. Öğrenme algoritması
(Derin Q-Öğrenme / DQN) ve sinir ağı, hiçbir hazır makine öğrenmesi
kütüphanesi (PyTorch, TensorFlow, Keras, stable-baselines vb.) kullanılmadan,
sadece **NumPy** ile sıfırdan yazılmıştır.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# Oyunu kendin oyna (ok tuşları)
python main.py play

# Yapay zekayı görsel olarak, kendi gözünle izleyerek eğit
python main.py train

# Pencere açmadan tam hızda eğit (çok daha hızlı öğrenir, arka planda çalıştır)
python main.py train --fast

# Belirli sayıda oyun eğitip dur
python main.py train --episodes 1000

# Eğitilmiş, en iyi modeli izle (yapay zeka artık kendi başına oynar)
python main.py watch
```

Eğitim, `Ctrl+C` ile veya pencereyi kapatarak güvenle durdurulabilir;
o ana kadarki ilerleme `model/last_model.npz` içine kaydedilir ve bir
sonraki `train` çalıştırmasında kaldığı yerden devam eder. Rekor
kırıldıkça `model/best_model.npz` güncellenir; `watch` modu varsayılan
olarak bunu kullanır.

## Nasıl çalışıyor?

- **`game.py`** — Pygame ile yazılmış oyun motoru ve görselleştirme.
- **`neural_network.py`** — Sıfırdan yazılmış sinir ağı: ileri yayılım,
  geri yayılım (backpropagation, elle türetilmiş gradyanlarla) ve Adam
  optimizasyon algoritması. Sadece NumPy matris işlemleri kullanılır.
- **`agent.py`** — DQN (Deep Q-Network) algoritması: durum çıkarımı
  (11 özellik: tehlikeler, yön, yemin konumu), epsilon-greedy keşif,
  deneyim tekrar belleği (experience replay) ve eğitim kararlılığı için
  ayrı bir hedef ağ (target network).
- **`trainer.py`** — Eğitim ve izleme döngüleri.
- **`helper.py`** — Eğitim sırasında skorların canlı grafiği (matplotlib).

Yılan her adımda 3 hareketten birini seçer: **düz git, sağa dön, sola
dön** (yönler yılanın baktığı yöne göredir). Yem yiyince `+10`, ölünce
`-10` ödül alır. Ajan, binlerce oyun oynadıkça bu ödülleri en
üst düzeye çıkaracak şekilde sinir ağının ağırlıklarını günceller ve
zamanla ustalaşır.

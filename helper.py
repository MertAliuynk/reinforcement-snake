"""
helper.py
---------
Eğitim sırasında skorların gelişimini canlı olarak çizen küçük bir
matplotlib yardımcı fonksiyonu. Ajanın gerçekten öğrenip öğrenmediğini
göz ile takip edebilmek için ayrı bir pencerede açılır.
"""

import matplotlib.pyplot as plt

plt.ion()
_fig = None
_ax = None


def plot(scores, mean_scores, epsilons=None):
    global _fig, _ax
    if _fig is None:
        _fig, _ax = plt.subplots(figsize=(7, 4.5))
        _fig.canvas.manager.set_window_title("Eğitim İlerlemesi")

    _ax.clear()
    _ax.set_title("Yılan RL Ajanı - Eğitim İlerlemesi")
    _ax.set_xlabel("Oyun Sayısı")
    _ax.set_ylabel("Skor")
    _ax.plot(scores, label="Skor", color="#2ecc71", linewidth=1, alpha=0.6)
    _ax.plot(mean_scores, label="Ortalama Skor", color="#3498db", linewidth=2)
    _ax.set_ylim(bottom=0)
    _ax.legend(loc="upper left")
    if scores:
        _ax.text(len(scores) - 1, scores[-1], str(scores[-1]))
    if mean_scores:
        _ax.text(len(mean_scores) - 1, mean_scores[-1], f"{mean_scores[-1]:.1f}")
    _fig.tight_layout()
    plt.pause(0.001)

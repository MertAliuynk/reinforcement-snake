"""
neural_network.py
------------------
Sıfırdan (NumPy dışında hiçbir kütüphane kullanmadan) yazılmış,
tam bağlantılı (fully-connected) bir sinir ağı.

Bu ağ, yapay zekamızın "beyni" olacak: Yılanın o anki durumunu
(state) girdi olarak alıp, her hareket için bir "Q değeri" (o
hareketin ne kadar iyi olduğunun tahmini) üretecek.

İçerik:
  - İleri yayılım (forward propagation)
  - Geri yayılım / backpropagation (zincir kuralı ile elle türetilmiş gradyanlar)
  - Adam optimizasyon algoritması (elle yazılmış)
  - Ağırlıkları kaydetme / yükleme (.npz)

Hiçbir yerde PyTorch, TensorFlow, Keras, scikit-learn vb. kullanılmıyor.
Sadece NumPy (matris çarpımı ve temel matematik için).
"""

from __future__ import annotations
import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(x.dtype)


class DenseLayer:
    """Tek bir tam bağlantılı katman: y = x @ W + b"""

    def __init__(self, in_size: int, out_size: int, activation: str = "relu"):
        # He başlatma (ReLU ile iyi çalışır): std = sqrt(2 / girdi_boyutu)
        limit = np.sqrt(2.0 / in_size)
        self.W = np.random.randn(in_size, out_size).astype(np.float64) * limit
        self.b = np.zeros((1, out_size), dtype=np.float64)
        self.activation = activation

        # Adam optimizer için momentum / hız terimleri (W ve b için ayrı ayrı)
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

        # Geri yayılım için ileri geçişte saklanan ara değerler
        self._x = None      # katmana giren değer
        self._z = None      # aktivasyondan önceki toplam (x @ W + b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        self._z = x @ self.W + self.b
        if self.activation == "relu":
            return relu(self._z)
        return self._z  # 'linear' -> aktivasyon yok (çıkış katmanı için)

    def backward(self, d_out: np.ndarray):
        """
        d_out: bu katmanın ÇIKIŞINA göre kayıp fonksiyonunun gradyanı.
        Geriye: bu katmanın GİRDİSİNE göre gradyanı döndürür (bir önceki
        katmana aktarılacak), ve kendi dW/db gradyanlarını hesaplar.
        """
        if self.activation == "relu":
            d_z = d_out * relu_derivative(self._z)
        else:
            d_z = d_out

        batch_size = self._x.shape[0]
        self.dW = self._x.T @ d_z / batch_size
        self.db = np.sum(d_z, axis=0, keepdims=True) / batch_size
        d_x = d_z @ self.W.T
        return d_x

    def adam_step(self, lr: float, t: int, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam optimizer güncellemesi (elle yazılmış)."""
        # W
        self.mW = beta1 * self.mW + (1 - beta1) * self.dW
        self.vW = beta2 * self.vW + (1 - beta2) * (self.dW ** 2)
        mW_hat = self.mW / (1 - beta1 ** t)
        vW_hat = self.vW / (1 - beta2 ** t)
        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

        # b
        self.mb = beta1 * self.mb + (1 - beta1) * self.db
        self.vb = beta2 * self.vb + (1 - beta2) * (self.db ** 2)
        mb_hat = self.mb / (1 - beta1 ** t)
        vb_hat = self.vb / (1 - beta2 ** t)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)


class NeuralNetwork:
    """
    Basit çok katmanlı algılayıcı (MLP).
    Katman boyutları dışarıdan verilir, örn: [11, 256, 256, 3]
    Son katman 'linear' (Q değerleri negatif de olabileceği için).
    """

    def __init__(self, layer_sizes: list[int], lr: float = 0.001):
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.t = 0  # Adam için zaman adımı sayacı

        self.layers: list[DenseLayer] = []
        n = len(layer_sizes)
        for i in range(n - 1):
            is_last = (i == n - 2)
            activation = "linear" if is_last else "relu"
            self.layers.append(DenseLayer(layer_sizes[i], layer_sizes[i + 1], activation))

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Gradyan hesaplamadan sadece çıktı üretir (inference)."""
        return self.forward(x)

    def train_step(self, x: np.ndarray, y_target: np.ndarray) -> float:
        """
        Tek bir eğitim adımı: ileri geçiş + MSE kaybı + geri yayılım +
        Adam güncellemesi. y_target: hedef Q değerleri (aynı şekilde x kadar
        satır, çıkış boyutu kadar sütun).
        Döndürür: bu adımdaki kayıp (loss) değeri.
        """
        y_pred = self.forward(x)

        # MSE kaybı: L = mean((y_pred - y_target)^2)
        diff = y_pred - y_target
        loss = np.mean(diff ** 2)

        # dL/dy_pred
        d_out = 2.0 * diff / diff.shape[0]

        # Geri yayılım: katmanları sondan başa doğru gez
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)

        # Ağırlıkları güncelle
        self.t += 1
        for layer in self.layers:
            layer.adam_step(self.lr, self.t)

        return float(loss)

    # --- kaydet / yükle -------------------------------------------------
    def save(self, path: str):
        data = {}
        for i, layer in enumerate(self.layers):
            data[f"W{i}"] = layer.W
            data[f"b{i}"] = layer.b
        np.savez(path, layer_sizes=np.array(self.layer_sizes), **data)

    def load(self, path: str):
        data = np.load(path)
        for i, layer in enumerate(self.layers):
            layer.W = data[f"W{i}"]
            layer.b = data[f"b{i}"]

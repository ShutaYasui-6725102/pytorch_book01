# =========================
# 0) セットアップ
# =========================
import numpy as np
import torch
import matplotlib.pyplot as plt

# 可視化を大きめに
plt.rcParams["figure.figsize"] = (5.2, 4.0)

# =========================
# 1) 生データ（身長, 体重）
# =========================
sampleData1 = np.array([
    [166., 58.7],
    [176., 75.7],
    [171., 62.1],
    [173., 70.4],
    [169., 60.1],
])
x = sampleData1[:, 0]  # 身長
y = sampleData1[:, 1]  # 体重

# 散布図（加工前）
plt.scatter(x, y, c='k', s=50)
plt.xlabel('x: height (cm)')
plt.ylabel('y: weght (kg)')
plt.title('sinntyoutotaijuunosannpuzu(kakoumae)')
plt.show()

# =========================
# 2) 中心化（平均値を引く）
# =========================
x_mean, y_mean = x.mean(), y.mean()
X = x - x_mean
Y = y - y_mean

# 散布図（加工後）
plt.scatter(X, Y, c='k', s=50)
plt.xlabel('X')
plt.ylabel('Y')
plt.title('kakougonosannpuzu')
plt.show()

# =========================
# 3) テンソル化
# =========================
X = torch.tensor(X).float()
Y = torch.tensor(Y).float()
print(X)  # tensor([-5., 5., 0., 2., -2.])
print(Y)  # tensor([-6.7000, 10.3000, -3.3000, 5.0000, -5.3000])

# =========================
# 4) 予測関数の定義
# =========================
# パラメータ（学習対象）
W = torch.tensor(1.0, requires_grad=True).float()
B = torch.tensor(1.0, requires_grad=True).float()

def pred(X):
    return W * X + B

# 予測してみる
Yp = pred(X)
print(Yp)  # 例: tensor([-4.,  6.,  1.,  3., -1.], grad_fn=<AddBackward0>)

# =========================
# 5) 損失（MSE）を定義
# =========================
def mse(Yp, Y):
    return ((Yp - Y) ** 2).mean()

loss = mse(Yp, Y)
print(loss)  # 例: tensor(13.3520, grad_fn=<MeanBackward0>)

# 計算グラフ上での勾配（自動微分）
loss.backward()
print(W.grad)  # 例: tensor(-19.0400)
print(B.grad)  # 例: tensor(2.0000)

# =========================
# 6) 1回だけパラメータ更新（手実装）
# =========================
lr = 0.001
with torch.no_grad():
    W -= lr * W.grad
    B -= lr * B.grad

# 勾配をリセット（累積防止）
W.grad.zero_()
B.grad.zero_()

print(W, B)

# =========================
# 7) 繰り返し学習（手実装版）
# =========================
# 初期化し直してから実験
W = torch.tensor(1.0, requires_grad=True).float()
B = torch.tensor(1.0, requires_grad=True).float()

num_epochs = 500
lr = 0.001

history = np.zeros((0, 2))  # [epoch, loss] を積む

for epoch in range(num_epochs):
    # 予測
    Yp = pred(X)

    # 損失
    loss = mse(Yp, Y)

    # 勾配計算
    loss.backward()

    # パラメータ更新（no_gradで）
    with torch.no_grad():
        W -= lr * W.grad
        B -= lr * B.grad

    # 勾配の初期化
    W.grad.zero_()
    B.grad.zero_()

    # 記録（例では10epochごと）
    if (epoch % 10) == 0:
        item = np.array([epoch, loss.item()])
        history = np.vstack((history, item))
        print(f'epoch = {epoch:4d}  loss = {loss.item():.4f}')

# 結果
print('# パラメータの最終値')
print('W =', W.detach().numpy())
print('B =', B.detach().numpy())

print('# 損失の確認')
print(f'初期状態: 損失 = {history[0,1]:.4f}')
print(f'最終状態: 損失 = {history[-1,1]:.4f}')

# 学習曲線（損失）
plt.plot(history[:,0], history[:,1], 'b')
plt.xlabel('kurikaesikaisuu')
plt.ylabel('sonnsitu')
plt.title('gakushuukyokusenn(sonnsitu)')
plt.show()

# =========================
# 8) 回帰直線のプロット（加工後の座標）
# =========================
x_range = torch.linspace(X.min().item(), X.max().item(), 100)
with torch.no_grad():
    y_range = pred(x_range)

plt.scatter(X.numpy(), Y.numpy(), c='k', s=50)
plt.plot(x_range.numpy(), y_range.numpy(), lw=2, c='b')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('sinntyoutotaijuuno')
plt.show()

# =========================
# 9) 元の座標系で回帰直線を描く（加工前）
#     y = W*x + (y_mean - W*x_mean + B)
# =========================
Wv = W.item()
Bv = B.item()
bias_in_original = y_mean - Wv * x_mean + Bv  # 元座標での切片

x_line = np.linspace(x.min(), x.max(), 100)
y_line = Wv * x_line + bias_in_original

plt.scatter(x, y, c='k', s=50)
plt.plot(x_line, y_line, lw=2, c='b')
plt.xlabel('x: hight (cm)')
plt.ylabel('y: wewght (kg)')
plt.title('sinntyoutotaijuu')
plt.show()

# =========================
# 10) Optimizer（SGD）版
# =========================
# 初期化
W = torch.tensor(1.0, requires_grad=True).float()
B = torch.tensor(1.0, requires_grad=True).float()
num_epochs = 500
lr = 0.001

import torch.optim as optim
optimizer = optim.SGD([W, B], lr=lr)

history_sgd = np.zeros((0, 2))

for epoch in range(num_epochs):
    Yp = pred(X)
    loss = mse(Yp, Y)
    loss.backward()

    optimizer.step()
    optimizer.zero_grad()

    if (epoch % 10) == 0:
        item = np.array([epoch, loss.item()])
        history_sgd = np.vstack((history_sgd, item))

print('# SGD版 最終値')
print('W =', W.detach().numpy())
print('B =', B.detach().numpy())
print('初期損失 ~13.3520 を想定, 最終損失 ≈', history_sgd[-1,1])

# 学習曲線の比較（デフォルトSGD）
plt.plot(history[:,0], history[:,1], 'b', label='手実装（参考）')
plt.plot(history_sgd[:,0], history_sgd[:,1], 'c', label='SGD（デフォルト）')
plt.xlabel('kurikaesikaisuu')
plt.ylabel('sonnsitu')
plt.title('gakushuukyokusenn(sonnsitu)')
plt.legend()
plt.show()

# =========================
# 11) Optimizerのチューニング：momentum=0.9
# =========================
W = torch.tensor(1.0, requires_grad=True).float()
B = torch.tensor(1.0, requires_grad=True).float()
optimizer_m = optim.SGD([W, B], lr=lr, momentum=0.9)

history_m = np.zeros((0, 2))

for epoch in range(num_epochs):
    Yp = pred(X)
    loss = mse(Yp, Y)
    loss.backward()

    optimizer_m.step()
    optimizer_m.zero_grad()

    if (epoch % 10) == 0:
        item = np.array([epoch, loss.item()])
        history_m = np.vstack((history_m, item))

# 学習曲線の比較（デフォルト vs momentum）
plt.plot(history_sgd[:,0], history_sgd[:,1], 'b', label='デフォルト設定')
plt.plot(history_m[:,0], history_m[:,1], 'k', label='momentum=0.9')
plt.xlabel('kurikaesikaisuu')
plt.ylabel('sonnsitu')
plt.title('gakushuukyokusenn(sonnsitu)')
plt.legend()
plt.show()


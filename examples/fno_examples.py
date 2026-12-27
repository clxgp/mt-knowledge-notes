"""FNO 章节配套例子：四个温度读数的 DFT、谱截断与一层谱卷积（只依赖 numpy）。
运行：python3 fno_examples.py
"""
import numpy as np

# 1) 四个温度读数 x=(5,3,1,3)：DFT 应为 (12,4,0,4)
x = np.array([5.0, 3.0, 1.0, 3.0])
X = np.fft.fft(x)
print("DFT(5,3,1,3) =", np.round(X, 10))
assert np.allclose(X, [12, 4, 0, 4])
# 均值 3 = X0/4；2cos 分量对应 X1=X3=4（共轭对称）
print("mean =", X[0].real / 4)

# 2) Parseval：时域能量 = 频域能量 / N
print("sum|x|^2 =", np.sum(np.abs(x) ** 2), " sum|X|^2/N =", np.sum(np.abs(X) ** 2) / 4)

# 3) 谱层玩具：保留低频模态、逐频乘可学习权重、逆变换（单通道）
rng = np.random.default_rng(20261227)
n, modes = 64, 8
grid = np.linspace(0, 2 * np.pi, n, endpoint=False)
v = np.sin(grid) + 0.5 * np.sin(3 * grid) + 0.2 * np.sin(20 * grid)  # 含高频 20
V = np.fft.rfft(v)
R = rng.normal(size=modes) + 1j * rng.normal(size=modes)  # 可学习复权重（示意）
out = np.zeros_like(V)
out[:modes] = R * V[:modes]          # 只保留并缩放低 8 个模态，高频被截断
y = np.fft.irfft(out, n=n)
print("input energy =", np.sum(v ** 2), " output energy =", np.sum(y ** 2))
print("high-frequency mode 20 removed:", abs(np.fft.rfft(y)[20]) < 1e-10)

# 4) 分辨率无关性示意：同一组模态权重可用于不同网格长度
for n2 in (64, 128, 256):
    g2 = np.linspace(0, 2 * np.pi, n2, endpoint=False)
    v2 = np.sin(g2) + 0.5 * np.sin(3 * g2)
    V2 = np.fft.rfft(v2) * (n / n2)  # 归一化使系数与网格无关（示意）
    o2 = np.zeros_like(V2); o2[:modes] = R * V2[:modes]
    y2 = np.fft.irfft(o2, n=n2) * (n2 / n)
    print(f"n={n2}: y[0]={y2[0]:.6f} max|y|={np.max(np.abs(y2)):.6f}")

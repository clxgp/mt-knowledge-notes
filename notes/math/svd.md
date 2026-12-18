# 奇异值分解（SVD）原理

> 任意矩阵的作用，都可以拆成「换一组输入坐标轴 → 沿各轴拉伸 → 换到输出坐标轴」。

$$\mathbf A=\mathbf U\boldsymbol\Sigma\mathbf V^{\top}$$

若 $\mathbf A\in\mathbb R^{m\times n}$，则 $\mathbf U\in\mathbb R^{m\times m}$、$\boldsymbol\Sigma\in\mathbb R^{m\times n}$、$\mathbf V\in\mathbb R^{n\times n}$。$\mathbf U,\mathbf V$ 的列各自两两正交且长度为 1；$\boldsymbol\Sigma$ 只有对角元非零，记为奇异值 $\sigma_1\ge\sigma_2\ge\cdots\ge 0$。

## 它对向量做了什么

对输入 $\mathbf x\in\mathbb R^n$：$\mathbf A\mathbf x=\mathbf U\boldsymbol\Sigma\mathbf V^{\top}\mathbf x$。从右往左读：

1. $\mathbf V^{\top}\mathbf x$：把 $\mathbf x$ 在 $\mathbf V$ 的列（右奇异向量）这组正交基下表示；
2. $\boldsymbol\Sigma$：第 $i$ 个分量乘以 $\sigma_i$（拉伸或压缩，$\sigma_i=0$ 的方向被压没）；
3. $\mathbf U$：把结果搬到输出空间的正交基（左奇异向量）上。

## 为什么一定存在

$\mathbf A^{\top}\mathbf A$ 是对称半正定矩阵，可正交对角化：$\mathbf A^{\top}\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{\top}$，特征值 $\lambda_i\ge 0$。取 $\sigma_i=\sqrt{\lambda_i}$，再令 $\mathbf u_i=\mathbf A\mathbf v_i/\sigma_i$（$\sigma_i>0$ 时），就得到左奇异向量。维度检查：$\mathbf A\mathbf v_i$ 是 $m\times1$，所以 $\mathbf u_i\in\mathbb R^m$。

## 截断与低秩近似

只保留前 $r$ 个奇异值得到 $\mathbf A_r=\sum_{i=1}^{r}\sigma_i\mathbf u_i\mathbf v_i^{\top}$。Eckart–Young 定理说，这是所有秩 $\le r$ 矩阵中 Frobenius 范数下最接近 $\mathbf A$ 的一个，误差平方等于被丢掉的 $\sum_{i>r}\sigma_i^2$。

## 和大地电磁的联系

- **POD 模板**：NI-RB 里对快照矩阵做 SVD，左奇异向量就是降阶基（模板），奇异值衰减速度决定要保留几个模态。
- **截断去噪**：小奇异值方向往往对应噪声，截断相当于把信号投影到主子空间。
- **反演正则化**：Jacobian 的小奇异值方向是数据约束不住的模型方向，正则化本质上是抑制这些方向被噪声放大。

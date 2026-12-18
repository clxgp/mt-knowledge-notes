# 共轭梯度法（CG）推导要点

解对称正定方程 $\mathbf A\mathbf x=\mathbf b$，$\mathbf A\in\mathbb R^{n\times n}$。等价于极小化二次函数

$$\phi(\mathbf x)=\tfrac12\mathbf x^{\top}\mathbf A\mathbf x-\mathbf b^{\top}\mathbf x,$$

因为 $\nabla\phi=\mathbf A\mathbf x-\mathbf b$，梯度为零即方程的解。

## 为什么不用最速下降

最速下降沿负梯度走，方向彼此垂直，在狭长山谷（条件数大）里来回折返、收敛极慢。CG 的想法：每一步选一个与之前所有方向 **$\mathbf A$-共轭** 的方向，即 $\mathbf p_i^{\top}\mathbf A\mathbf p_j=0\ (i\ne j)$，保证新一步不会破坏前面已极小化的方向。$n$ 个共轭方向至多 $n$ 步精确到达极小点（精确算术下）。

## 递推公式

从初值 $\mathbf x_0$ 出发，残差 $\mathbf r_0=\mathbf b-\mathbf A\mathbf x_0$，$\mathbf p_0=\mathbf r_0$。每步：

$$\alpha_k=\frac{\mathbf r_k^{\top}\mathbf r_k}{\mathbf p_k^{\top}\mathbf A\mathbf p_k},\qquad
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf p_k,\qquad
\mathbf r_{k+1}=\mathbf r_k-\alpha_k\mathbf A\mathbf p_k,$$

$$\beta_k=\frac{\mathbf r_{k+1}^{\top}\mathbf r_{k+1}}{\mathbf r_k^{\top}\mathbf r_k},\qquad
\mathbf p_{k+1}=\mathbf r_{k+1}+\beta_k\mathbf p_k.$$

关键推导点：$\alpha_k$ 由「沿 $\mathbf p_k$ 一维极小化 $\phi$」得到，对 $\alpha$ 求导令其为零；$\beta_k$ 由「$\mathbf p_{k+1}$ 与 $\mathbf p_k$ 共轭」定出，而残差彼此正交（$\mathbf r_i^{\top}\mathbf r_j=0$）让公式化简成上面的比值形式。每步只需一次矩阵-向量乘 $\mathbf A\mathbf p_k$。

## 和大地电磁反演的联系

Gauss–Newton 步要解 $\mathbf H\Delta\mathbf m=-\nabla\Phi$。模型参数成千上万时 $\mathbf H$ 的直接分解（$LDL^{\top}$）填充太贵，CG 只需 $\mathbf H\mathbf v$ 乘积——而 $\mathbf H\mathbf v=\mathbf J^{\top}\mathbf C_d^{-1}(\mathbf J\mathbf v)+\mathbf C_m^{-1}\mathbf v$ 可以用一次正演灵敏度乘和一次伴随乘算出，不必显式组装 $\mathbf H$。预条件（preconditioner）的作用是把条件数压小，让 CG 步数更少。

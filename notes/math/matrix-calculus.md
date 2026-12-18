# 矩阵求导速查表：从求和式到贝叶斯反演

> 今天下午的结论压缩成一页：**求和式是地基，微分法是工具，布局约定只决定打包时转不转置。**

## 1. 先定维度，再谈公式

设数据 $\mathbf d\in\mathbb R^n$，模型 $\mathbf m,\mathbf m_0\in\mathbb R^p$，灵敏度矩阵 $\mathbf G\in\mathbb R^{n\times p}$，$\mathbf C_d\in\mathbb R^{n\times n}$，$\mathbf C_m\in\mathbb R^{p\times p}$（均对称正定）。

- 向量对向量求导（Jacobian，分子布局）：$\dfrac{\partial\mathbf y}{\partial\mathbf x}$ 的行数 = 输出维度，列数 = 输入维度；判据是 $d\mathbf y=\mathbf J\,d\mathbf x$ 能乘起来。
- 分母布局（你的矩阵理论书）：分母分量决定行、分子分量决定列，结果是 Jacobian 的转置。
- 标量梯度 $\nabla_{\mathbf x}f$ 按惯例写成与 $\mathbf x$ 同形状的列向量（分母布局），与 Jacobian 约定混用是文献常态——靠维度判断作者用哪套。

## 2. 自由指标与哑指标（识别求和结构的核心）

- **自由指标**（未被求和）决定结果形状：$v_i=\sum_j\cdots$ 是向量，$M_{ij}=\sum_k\cdots$ 是矩阵，无自由指标是标量。
- **哑指标**（被 $\sum$ 消掉）对应矩阵乘法中被消掉的中间维度。
- 求和指标在矩阵中的位置"反了"，打包时就出现转置：$v_j=\sum_i A_{ij}y_i \Rightarrow \mathbf v=\mathbf A^T\mathbf y$。

| 求和式 | 矩阵形式 |
|---|---|
| $s=\sum_i a_ix_i$ | $\mathbf a^T\mathbf x$ |
| $v_i=\sum_j A_{ij}x_j$ | $\mathbf A\mathbf x$ |
| $v_j=\sum_i A_{ij}y_i$ | $\mathbf A^T\mathbf y$ |
| $s=\sum_i\sum_j x_iB_{ij}x_j$ | $\mathbf x^T\mathbf B\mathbf x$ |
| $M_{ij}=\sum_k D_{ik}C_{kj}$ | $\mathbf D\mathbf C$ |
| $M_{ij}=\sum_k E_{ki}C_{kj}$ | $\mathbf E^T\mathbf C$ |

## 3. 微分法三步（日常推导）

1. 对目标函数取微分 $d\Phi$，把含 $d\mathbf m$ 的项收集成 $(\cdots)^T d\mathbf m$ 的形式；
2. 标量转置等于自身，用它把 $d\mathbf m$ 挪到最右边；
3. 括号里的列向量就是梯度 $\nabla_{\mathbf m}\Phi$。

常用微分：$d(\mathbf a^T\mathbf x)=\mathbf a^T d\mathbf x$；$d(\mathbf x^T\mathbf B\mathbf x)=2\mathbf x^T\mathbf B\,d\mathbf x$（$\mathbf B$ 对称时；不对称则 $(\mathbf B+\mathbf B^T)$）。

## 4. 落到贝叶斯反演目标函数

$$\Phi(\mathbf m)=\tfrac12(\mathbf d-\mathbf G\mathbf m)^T\mathbf C_d^{-1}(\mathbf d-\mathbf G\mathbf m)+\tfrac12(\mathbf m-\mathbf m_0)^T\mathbf C_m^{-1}(\mathbf m-\mathbf m_0)$$

$$\nabla_{\mathbf m}\Phi=-\mathbf G^T\mathbf C_d^{-1}(\mathbf d-\mathbf G\mathbf m)+\mathbf C_m^{-1}(\mathbf m-\mathbf m_0)\quad(p\times1)$$

$$\nabla^2_{\mathbf m}\Phi=\mathbf G^T\mathbf C_d^{-1}\mathbf G+\mathbf C_m^{-1}\quad(p\times p)$$

- $\mathbf G^T$ 的来历：$\partial\Phi_d/\partial m_k=-\sum_i G_{ik}(\mathbf C_d^{-1}\mathbf r)_i$，求和指标 $i$ 原是 $\mathbf G$ 的行指标，打包后成 $\mathbf G^T$ 的列指标。
- 令梯度为零即得后验均值（线性高斯情形）的正规方程；Hessian 的逆就是后验协方差。
- 非线性正演 $\mathbf d=\mathbf F(\mathbf m)$ 时，把 $\mathbf G$ 换成 Jacobian $\partial\mathbf F/\partial\mathbf m$（$n\times p$），梯度公式不变；Hessian 多出一项含残差与二阶导数，Gauss–Newton 近似将其略去——这正是大地电磁反演迭代的骨架。

## 5. 自检清单

1. 每个矩阵乘法的相邻维度对得上吗？
2. 梯度与模型向量同形状吗？Hessian 是 $p\times p$ 且对称吗？
3. 转置出现的位置，能用一句话说清"哪个指标被求和、位置反了"吗？
4. 拿不准就退回分量求和式——它永远不会错。

# LDL^T 与贝叶斯反演：解方程的那一步

昨天下午你推的是矩阵求导（梯度、Hessian 从哪来），昨晚推的是 $LU/LDL^T$（方程怎么解）。把两条线接起来，就是大地电磁贝叶斯反演每一步迭代实际在做的事。

## 1. Hessian 天然是对称矩阵

目标函数（线性化后，$\mathbf J$ 为 Jacobian，$\mathbf r=\mathbf d-\mathbf J\mathbf m$）：

$$\Phi(\mathbf m)=\tfrac12\mathbf r^T\mathbf C_d^{-1}\mathbf r+\tfrac12(\mathbf m-\mathbf m_0)^T\mathbf C_m^{-1}(\mathbf m-\mathbf m_0)$$

$$\nabla\Phi=-\mathbf J^T\mathbf C_d^{-1}\mathbf r+\mathbf C_m^{-1}(\mathbf m-\mathbf m_0),\qquad \mathbf H=\mathbf J^T\mathbf C_d^{-1}\mathbf J+\mathbf C_m^{-1}$$

$\mathbf H$ 对称不是巧合：$(\mathbf J^T\mathbf C_d^{-1}\mathbf J)^T=\mathbf J^T\mathbf C_d^{-T}\mathbf J=\mathbf J^T\mathbf C_d^{-1}\mathbf J$。而且只要 $\mathbf C_m^{-1}$ 正定，$\mathbf H$ 就正定——这正是 $LDL^T$ 分解能顺利进行（所有主元 $d_i>0$）的条件。

## 2. Gauss–Newton 步 = 解一个对称方程组

令梯度为零（或线性化一步），要解的是

$$\mathbf H\,\Delta\mathbf m=-\nabla\Phi$$

实际计算**不求 $\mathbf H^{-1}$**，而是分解 $\mathbf H=\mathbf L\mathbf D\mathbf L^T$（$\mathbf L$ 单位下三角），再依次解三个三角方程：

$$\mathbf L\mathbf y=-\nabla\Phi,\qquad \mathbf D\mathbf z=\mathbf y,\qquad \mathbf L^T\Delta\mathbf m=\mathbf z$$

前代、逐分量除以 $d_i$、回代——就是你昨晚推的逐行计算顺序。分解一次之后，换右端项只需重做三角求解，所以多个正则化参数试算、多个先验样本时特别划算。

## 3. 和你书上约定的对应

你书上用 Crout 约定 $u_{ii}=1$，主元放在 $\mathbf L$ 的对角线上。对称情形下 $u_{ij}=l_{ji}/l_{ii}$（你用归纳法证的那条）。把主元单独抽出来：

$$\mathbf A=\underbrace{(\tilde{\mathbf L}\mathbf D)}_{\text{书上的 }\mathbf L}\;\underbrace{\tilde{\mathbf L}^T}_{\text{书上的 }\mathbf U},\qquad \tilde{\mathbf L}=\mathbf L\mathbf D^{-1}\ \text{为单位下三角}$$

所以两种写法的关系一句话：**书上的 $\mathbf L$ = 单位 $\tilde{\mathbf L}$ 乘 $\mathbf D$，书上的 $\mathbf U$ = $\tilde{\mathbf L}^T$**。分量公式（单位 $\mathbf L$ 约定）：

$$d_i=a_{ii}-\sum_{k<i}l_{ik}^2 d_k,\qquad l_{ji}=\frac{a_{ji}-\sum_{k<i}l_{jk}d_k l_{ik}}{d_i}\ (j>i)$$

自由指标是 $i$（当前列），哑指标是 $k$——和矩阵求导时识别自由/哑指标是同一套眼光。

## 4. $d_i$ 的符号是诊断信号

- 全部 $d_i>0$ ⟺ $\mathbf H$ 正定，极小点唯一，分解无须选主元；
- 出现 $d_i\le 0$：Hessian 不定或奇异。反演里常见原因是先验太弱（$\mathbf C_m^{-1}$ 接近奇异）或 Jacobian 有零空间方向——这时加正则化本质上就是在把 $d_i$ 抬回正数。Cholesky 是 $d_i>0$ 时把 $\sqrt{d_i}$ 吸收进 $\mathbf L$ 的特例：$\mathbf H=(\mathbf L\mathbf D^{1/2})(\mathbf L\mathbf D^{1/2})^T$。

## 5. 后验协方差与采样也靠它

线性高斯情形后验协方差 $\mathbf C_{\text{post}}=\mathbf H^{-1}=\mathbf L^{-T}\mathbf D^{-1}\mathbf L^{-1}$。抽后验样本时不用求逆：取 $\boldsymbol\xi\sim\mathcal N(\mathbf 0,\mathbf I)$，解三角方程 $\mathbf L^T\mathbf x=\mathbf D^{-1/2}\boldsymbol\xi$，则 $\mathbf x$ 的协方差恰好是 $\mathbf H^{-1}$。CURIE 这类贝叶斯反演里"从后验抽样"在计算上就是这一步三角求解。

## 6. 大地电磁里的现实提醒

模型参数成千上万时，$\mathbf H$ 虽稀疏，$\mathbf L$ 却会填充（fill-in）变稠密，直接 $LDL^T$ 可能太贵，于是改用共轭梯度等迭代法，只需矩阵-向量乘 $\mathbf H\mathbf v$。判断用哪条路线，看的正是昨晚那套逐行公式的计算量随规模怎么涨。

---

**一句话收尾**：矩阵求导给你 $\nabla\Phi$ 和 $\mathbf H$，$LDL^T$ 负责把 $\mathbf H\Delta\mathbf m=-\nabla\Phi$ 解出来——昨天的两段推导合起来，就是一次完整的反演迭代。

# 高斯过程回归（GPML 第 2 章全内容）

> 本篇按 Rasmussen & Williams《Gaussian Processes for Machine Learning》第 2 章 *Regression* 的结构（2.1–2.9）逐节讲解，公式保留原书编号，正文用自己的话重述并配数值例子。原章 PDF：[gaussianprocess.org/gpml/chapters/RW2.pdf](https://gaussianprocess.org/gpml/chapters/RW2.pdf)。配套交互图在 Muse 的 Space「GPML 第2章中文学习网页」。

## 一条主线

高斯过程回归做的事情只有一件：**对函数放一个先验分布，用观测数据把它更新成后验分布，预测时给出完整的分布（均值 + 不确定性），而不是只给一个数。**

同一件事有两种等价视角：

- **权重空间视角（2.1）**：不确定性放在参数 $\mathbf w$ 上，函数是参数的线性组合。先验 $\to$ 似然 $\to$ 后验 $\to$ 预测，每一步都是高斯，所以全程解析可算。
- **函数空间视角（2.2）**：不确定性直接放在函数 $f$ 上。任意有限个函数值服从联合高斯，观测到一部分后，用高斯条件分布公式得到其余位置的分布。

两种视角在数学上等价（2.1.2 的核技巧就是桥梁），区别只在计算上：权重空间的代价随参数个数 $N$ 增长，函数空间的代价随数据个数 $n$ 增长。当 $N$ 很大甚至无穷时，只能用函数空间。

### 符号与维度

| 符号 | 含义 | 维度 |
|---|---|---|
| $\mathbf x_i$ | 第 $i$ 个训练输入 | $D\times 1$ |
| $X$ | 设计矩阵，**每列一个样本**（与统计学惯例转置） | $D\times n$ |
| $\mathbf y$ | 训练观测 | $n\times 1$ |
| $\mathbf w$ | 权重（参数） | $D\times 1$ |
| $\Sigma_p$ | 权重先验协方差 | $D\times D$ |
| $\sigma_n^2$ | 观测噪声方差 | 标量 |
| $K=K(X,X)$ | 训练点核矩阵，$K_{ij}=k(\mathbf x_i,\mathbf x_j)$ | $n\times n$ |
| $\mathbf k_*$ | 测试点与训练点的核向量 | $n\times 1$ |
| $k_{**}$ | 测试点自核 $k(\mathbf x_*,\mathbf x_*)$ | 标量 |

全篇贯穿一个手算例子：3 个训练点 $(-1,-1)$、$(0,0)$、$(1,2)$。

## 2.1 权重空间视角

### 2.1.1 标准线性模型

模型是带高斯噪声的线性函数：

$$f(\mathbf x)=\mathbf x^\top\mathbf w,\qquad y=f(\mathbf x)+\varepsilon \tag{2.1}$$

$$\varepsilon\sim\mathcal N(0,\sigma_n^2) \tag{2.2}$$

偏置（截距）不单独写：把输入增广一维恒为 1，偏置就成了 $\mathbf w$ 的第一个分量。我们的例子里 $f(x)=w_1+w_2x$，增广输入 $\mathbf x=(1,x)^\top$，设计矩阵

$$X=\begin{bmatrix}1&1&1\\-1&0&1\end{bmatrix}\in\mathbb R^{2\times3},\qquad \mathbf y=(-1,0,2)^\top.$$

**似然**：噪声独立同分布，所以 $n$ 个观测的联合似然是各点似然的乘积，合并成一个多元高斯：

$$p(\mathbf y\mid X,\mathbf w)=\prod_{i=1}^n p(y_i\mid\mathbf x_i,\mathbf w)=\frac{1}{(2\pi\sigma_n^2)^{n/2}}\exp\!\left(-\frac{1}{2\sigma_n^2}|\mathbf y-X^\top\mathbf w|^2\right)=\mathcal N(X^\top\mathbf w,\ \sigma_n^2 I) \tag{2.3}$$

注意 $X^\top\mathbf w\in\mathbb R^n$：$X^\top$ 是 $n\times D$，$\mathbf w$ 是 $D\times1$，乘积第 $i$ 个分量正是 $\mathbf x_i^\top\mathbf w$。

**先验**：对权重放零均值高斯先验，协方差 $\Sigma_p$ 表达「参数大概能有多大、彼此是否相关」的信念：

$$\mathbf w\sim\mathcal N(\mathbf 0,\Sigma_p) \tag{2.4}$$

**后验**：似然与先验都是高斯，指数部分都是 $\mathbf w$ 的二次型，乘积仍是高斯。后验为

$$p(\mathbf w\mid X,\mathbf y)=\mathcal N(\bar{\mathbf w},A^{-1}),\qquad A=\sigma_n^{-2}XX^\top+\Sigma_p^{-1},\qquad \bar{\mathbf w}=\sigma_n^{-2}A^{-1}X\mathbf y \tag{2.5, 2.6}$$

推导就是配方：对数后验 $\propto -\frac{1}{2\sigma_n^2}|\mathbf y-X^\top\mathbf w|^2-\frac12\mathbf w^\top\Sigma_p^{-1}\mathbf w$，展开后 $\mathbf w$ 的二次项系数矩阵是 $\sigma_n^{-2}XX^\top+\Sigma_p^{-1}=A$，一次项系数是 $\sigma_n^{-2}X\mathbf y$；与高斯标准型 $-\frac12(\mathbf w-\bar{\mathbf w})^\top A(\mathbf w-\bar{\mathbf w})$ 对照，立刻读出后验精度 $A$ 与后验均值 $\bar{\mathbf w}=A^{-1}\sigma_n^{-2}X\mathbf y$。

记住 $A$ 的结构：**后验精度 = 数据精度 + 先验精度，精度直接相加**。数据越多，$\sigma_n^{-2}XX^\top$ 越大，后验越集中；先验精度 $\Sigma_p^{-1}$ 起正则化作用，防止参数跑到无穷远。

**预测**：测试点 $\mathbf x_*$ 处的函数值 $f_*=\mathbf x_*^\top\mathbf w$ 是高斯向量 $\mathbf w$ 的线性变换，所以仍是高斯：

$$f_*\mid\mathbf x_*,X,\mathbf y\ \sim\ \mathcal N\!\left(\sigma_n^{-2}\mathbf x_*^\top A^{-1}X\mathbf y,\ \mathbf x_*^\top A^{-1}\mathbf x_*\right) \tag{2.7}$$

若预测的是带噪声的观测 $y_*$，均值不变，方差再加 $\sigma_n^2$。

#### 3 点例子（全程手算）

取 $\Sigma_p=I$、$\sigma_n^2=1$。先算 $XX^\top=\begin{bmatrix}3&0\\0&2\end{bmatrix}$（两行正交，因为 $\sum x_i=0$），于是

$$A=XX^\top+I=\begin{bmatrix}4&0\\0&3\end{bmatrix},\qquad A^{-1}=\begin{bmatrix}1/4&0\\0&1/3\end{bmatrix},\qquad X\mathbf y=\begin{pmatrix}1\\3\end{pmatrix},\qquad \bar{\mathbf w}=A^{-1}X\mathbf y=\begin{pmatrix}1/4\\1\end{pmatrix}.$$

即 $w_1\sim\mathcal N(1/4,1/4)$、$w_2\sim\mathcal N(1,1/3)$，两者独立（$A$ 对角）。验算一遍配方：残差平方和 $|\mathbf y-X^\top\mathbf w|^2=5+3w_1^2+2w_2^2-2w_1-6w_2$，加上先验项 $w_1^2+w_2^2$ 得 $5+4w_1^2+3w_2^2-2w_1-6w_2=4(w_1-\frac14)^2+3(w_2-1)^2+\text{常数}$，与上面一致。

与最小二乘对比：最小二乘解是 $(1/3,\,3/2)$，贝叶斯后验均值 $(1/4,\,1)$ 被先验**向 0 收缩**——数据只有 3 个点时，先验不让斜率轻易冲到 1.5。

预测 $x_*=2$（$\mathbf x_*=(1,2)^\top$）：均值 $\frac14+2\cdot1=\frac94=2.25$；方差 $\mathbf x_*^\top A^{-1}\mathbf x_*=\frac14+\frac43=\frac{19}{12}\approx1.58$；预测带噪声观测则方差 $\frac{19}{12}+1=\frac{31}{12}\approx2.58$。离数据越远，$|\mathbf x_*|$ 越大，方差按二次型增长——这是线性模型表达「外推不确定」的机制。

### 2.1.2 输入投影到特征空间与核技巧

线性模型太僵硬。把输入先投影到特征空间 $\boldsymbol\phi(\mathbf x)\in\mathbb R^N$，再做线性模型：

$$f(\mathbf x)=\boldsymbol\phi(\mathbf x)^\top\mathbf w,\qquad \mathbf w\sim\mathcal N(\mathbf 0,\Sigma_p) \tag{2.8}$$

$N$ 可以比 $D$ 大得多，函数形状随之丰富。把 2.1.1 的公式里的 $X$ 换成 $\Phi$（$N\times n$，每列一个 $\boldsymbol\phi(\mathbf x_i)$），预测均值与方差为

$$\bar f_*=\sigma_n^{-2}\boldsymbol\phi_*^\top A^{-1}\Phi\mathbf y,\qquad \mathbb V[f_*]=\boldsymbol\phi_*^\top A^{-1}\boldsymbol\phi_*,\qquad A=\sigma_n^{-2}\Phi\Phi^\top+\Sigma_p^{-1} \tag{2.9}$$

问题是 $A$ 是 $N\times N$，$N$ 大时求逆昂贵。下面把式 (2.9) 具体改写成核形式；这不是重新做一次贝叶斯推断，而是用两个矩阵恒等式消去特征维数 $N$：均值用推送（push-through）恒等式，方差用 Woodbury 恒等式。

先把维度与核矩阵写清。$\boldsymbol\phi(\mathbf x)\in\mathbb R^N$，$\Phi=[\boldsymbol\phi(\mathbf x_1),\ldots,\boldsymbol\phi(\mathbf x_n)]\in\mathbb R^{N\times n}$（每列一个训练点的特征），$\Sigma_p\in\mathbb R^{N\times N}$，$A\in\mathbb R^{N\times N}$。定义核函数

$$k(\mathbf x,\mathbf x')=\boldsymbol\phi(\mathbf x)^\top\Sigma_p\boldsymbol\phi(\mathbf x') \tag{2.11}$$

则训练点两两的核值组成 Gram 矩阵，测试点与训练点的核值组成向量：

$$K=\Phi^\top\Sigma_p\Phi\in\mathbb R^{n\times n},\qquad K_{ij}=k(\mathbf x_i,\mathbf x_j),$$

$$\mathbf k_*=\Phi^\top\Sigma_p\boldsymbol\phi_*\in\mathbb R^{n\times1},\qquad (\mathbf k_*)_i=k(\mathbf x_i,\mathbf x_*),\qquad k_{**}=\boldsymbol\phi_*^\top\Sigma_p\boldsymbol\phi_*=k(\mathbf x_*,\mathbf x_*).$$

#### 均值：推送恒等式

关键恒等式是

$$\sigma_n^{-2}A^{-1}\Phi=\Sigma_p\Phi\left(K+\sigma_n^2 I\right)^{-1}. \tag{2.10}$$

不要背它，把左边乘上 $A$ 即可验证。由 $A=\Sigma_p^{-1}+\sigma_n^{-2}\Phi\Phi^\top$，

$$A\Sigma_p\Phi=\left(\Sigma_p^{-1}+\sigma_n^{-2}\Phi\Phi^\top\right)\Sigma_p\Phi=\Phi+\sigma_n^{-2}\Phi\left(\Phi^\top\Sigma_p\Phi\right)=\Phi+\sigma_n^{-2}\Phi K.$$

再用 $\Phi=\sigma_n^{-2}\Phi(\sigma_n^2 I)$ 把 $\Phi$ 提出：

$$A\Sigma_p\Phi=\sigma_n^{-2}\Phi\left(K+\sigma_n^2 I\right).$$

两边左乘 $A^{-1}$、右乘 $(K+\sigma_n^2 I)^{-1}$，就得到式 (2.10)。代回式 (2.9) 的均值，并用 $\Sigma_p$ 对称得到 $\boldsymbol\phi_*^\top\Sigma_p\Phi=(\Phi^\top\Sigma_p\boldsymbol\phi_*)^\top=\mathbf k_*^\top$：

$$\bar f_*=\boldsymbol\phi_*^\top\left[\Sigma_p\Phi\left(K+\sigma_n^2 I\right)^{-1}\right]\mathbf y=\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf y.$$

维度核对：$\mathbf k_*^\top$ 是 $1\times n$，$(K+\sigma_n^2 I)^{-1}$ 是 $n\times n$，$\mathbf y$ 是 $n\times1$，乘积是标量。

#### 方差：Woodbury 恒等式及其证明

方差里出现的是 $A^{-1}$ 本身，需要 Woodbury 恒等式。一般形式是：设 $P$ 为 $m\times m$ 可逆矩阵，$U$ 为 $m\times r$ 矩阵，$C$ 为 $r\times r$ 可逆矩阵，$V$ 为 $r\times m$ 矩阵，则

$$(P+UCV)^{-1}=P^{-1}-P^{-1}U\left(C^{-1}+VP^{-1}U\right)^{-1}VP^{-1}.$$

它把 $m\times m$ 矩阵的求逆换成 $r\times r$ 矩阵 $(C^{-1}+VP^{-1}U)$ 的求逆。证明只需验证右端确实是左端的逆。记 $M=C^{-1}+VP^{-1}U$，候选逆为 $B=P^{-1}-P^{-1}UM^{-1}VP^{-1}$。展开乘积：

$$(P+UCV)B=I-UM^{-1}VP^{-1}+UCVP^{-1}-UC\left(VP^{-1}U\right)M^{-1}VP^{-1}.$$

后三项提出左因子 $U$ 与右因子 $VP^{-1}$：

$$(P+UCV)B=I+U\left[-M^{-1}+C-C\left(VP^{-1}U\right)M^{-1}\right]VP^{-1}.$$

方括号内含 $M^{-1}$ 的两项合并为 $-[I+C(VP^{-1}U)]M^{-1}$；而由 $M$ 的定义，$I+C(VP^{-1}U)=C(C^{-1}+VP^{-1}U)=CM$，所以方括号内等于 $C-(CM)M^{-1}=0$。于是 $(P+UCV)B=I$，恒等式得证。

在我们的情形中 $A=\Sigma_p^{-1}+\sigma_n^{-2}\Phi\Phi^\top$，逐项对照 $P=\Sigma_p^{-1}$、$U=\Phi$、$C=\sigma_n^{-2}I_n$、$V=\Phi^\top$，并注意 $C^{-1}+VP^{-1}U=\sigma_n^2 I_n+\Phi^\top\Sigma_p\Phi=K+\sigma_n^2 I_n$，得到

$$A^{-1}=\Sigma_p-\Sigma_p\Phi\left(K+\sigma_n^2 I\right)^{-1}\Phi^\top\Sigma_p.$$

代回式 (2.9) 的方差：

$$\begin{aligned}
\mathbb V[f_*]&=\boldsymbol\phi_*^\top\Sigma_p\boldsymbol\phi_*-\boldsymbol\phi_*^\top\Sigma_p\Phi\left(K+\sigma_n^2 I\right)^{-1}\Phi^\top\Sigma_p\boldsymbol\phi_*\\
&=k_{**}-\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_*.
\end{aligned}$$

合并均值与方差，预测完全用核写出：

$$\bar f_*=\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf y,\qquad \mathbb V[f_*]=k_{**}-\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_* \tag{2.12}$$

注意 $\boldsymbol\phi$ 与 $\Sigma_p$ 单独都不再出现，只以组合 $\boldsymbol\phi(\mathbf x)^\top\Sigma_p\boldsymbol\phi(\mathbf x')$ 即核值的形式出现。记 $\boldsymbol\alpha=(K+\sigma_n^2 I)^{-1}\mathbf y$，均值可读作 $\bar f_*=\sum_{i=1}^n\alpha_i k(\mathbf x_*,\mathbf x_i)$：预测是训练点的核加权组合；方差是先验方差 $k_{**}$ 减去一个非负项，看到数据后不确定性只会减小。$\sigma_n^2 I$ 既对应观测噪声，也保证 $K+\sigma_n^2 I$ 可逆。

这就是**核技巧**：不需要显式算出 $\boldsymbol\phi$，只需给出核 $k$。$\boldsymbol\phi$ 可以是无穷维的（例如平方指数核对应的特征空间无穷维），计算量却只取决于数据个数 $n$。代价是求逆从 $N\times N$ 变成 $n\times n$：$n$ 很大时这反而成为瓶颈（2.2 节末尾谈复杂度）。

#### 数值验证：两种写法等价

取 $N=n=2$：$\boldsymbol\phi(\mathbf x_1)=(1,0)^\top$，$\boldsymbol\phi(\mathbf x_2)=(1,1)^\top$，$\boldsymbol\phi_*=(1,2)^\top$，$\Sigma_p=I$，$\sigma_n^2=1$，$\mathbf y=(2,3)^\top$。则 $\Phi=\begin{bmatrix}1&1\\0&1\end{bmatrix}$，$A=\Phi\Phi^\top+I=\begin{bmatrix}3&1\\1&2\end{bmatrix}$，$K=\Phi^\top\Phi=\begin{bmatrix}1&1\\1&2\end{bmatrix}$，$\mathbf k_*=\Phi^\top\boldsymbol\phi_*=(1,3)^\top$。权重空间写法给出 $\bar f_*=\boldsymbol\phi_*^\top A^{-1}\Phi\mathbf y=3$、$\mathbb V[f_*]=\boldsymbol\phi_*^\top A^{-1}\boldsymbol\phi_*=2$；核写法中 $(K+I)^{-1}\mathbf y=(0.6,0.8)^\top$，$\bar f_*=\mathbf k_*^\top(0.6,0.8)^\top=0.6+2.4=3$，$\mathbb V[f_*]=k_{**}-\mathbf k_*^\top(K+I)^{-1}\mathbf k_*=5-3=2$。两条路结果完全一致。

```python
import numpy as np
Phi = np.array([[1., 1.], [0., 1.]])   # 列是 phi(x1), phi(x2)
phis = np.array([1., 2.]); y = np.array([2., 3.]); sn2 = 1.0
A = Phi @ Phi.T / sn2 + np.eye(2)       # Sigma_p = I
print(phis @ np.linalg.inv(A) @ Phi @ y / sn2,
      phis @ np.linalg.inv(A) @ phis)   # 权重空间写法: 3.0 2.0
K = Phi.T @ Phi; ks = Phi.T @ phis
print(ks @ np.linalg.inv(K + sn2*np.eye(2)) @ y,
      phis @ phis - ks @ np.linalg.inv(K + sn2*np.eye(2)) @ ks)  # 核写法: 3.0 2.0
```

#### 二次特征例子

取 $\boldsymbol\phi(x)=(1,x,x^2)^\top$、$\Sigma_p=I$，则 $k(x,x')=1+xx'+(xx')^2$。训练数据仍是前面人为选定的 3 点

$$(x_1,y_1)=(-1,-1),\qquad (x_2,y_2)=(0,0),\qquad (x_3,y_3)=(1,2),$$

即训练输入为 $-1,0,1$（选它们只是为了简单、对称、便于手算；真实问题中它们就是实际观测位置），$\mathbf y=(-1,0,2)^\top$。Gram 矩阵的元素是训练输入两两代入核函数，$K_{ij}=k(x_i,x_j)$：

$$K=\begin{bmatrix}k(-1,-1)&k(-1,0)&k(-1,1)\\k(0,-1)&k(0,0)&k(0,1)\\k(1,-1)&k(1,0)&k(1,1)\end{bmatrix}=\begin{bmatrix}3&1&1\\1&1&1\\1&1&3\end{bmatrix}.$$

取 $\sigma_n^2=1$，解 $(K+I)\boldsymbol\alpha=\mathbf y$ 得 $\boldsymbol\alpha=\left(-\tfrac38,-\tfrac18,\tfrac58\right)^\top$。预测 $x_*=2$ 时，$\mathbf k_*$ 是每个训练输入与测试点的核值：$\mathbf k_*=(k(-1,2),k(0,2),k(1,2))^\top=(3,1,7)^\top$，均值 $\mathbf k_*^\top\boldsymbol\alpha=-\frac98-\frac18+\frac{35}8=\frac{25}8=3.125$，方差 $k_{**}-\mathbf k_*^\top(K+I)^{-1}\mathbf k_*=21-\frac{319}{24}=\frac{185}{24}\approx7.71$。二次曲线外推到 $x=2$ 均值冲高、方差暴涨——**核的选择就是函数形状与外推行为的先验**，选核等于选假设。

## 2.2 函数空间视角

### 高斯过程的定义

函数空间视角不是凭空换了一套模型，它就是 2.1 节权重先验在函数值上的投影。由 $f(\mathbf x)=\boldsymbol\phi(\mathbf x)^\top\mathbf w$、$\mathbf w\sim\mathcal N(\mathbf 0,\Sigma_p)$，任意一点的函数值均值为 $\mathbb E[f(\mathbf x)]=\boldsymbol\phi(\mathbf x)^\top\mathbb E[\mathbf w]=0$，任意两点的函数值协方差为

$$\operatorname{cov}\big(f(\mathbf x),f(\mathbf x')\big)=\mathbb E\big[\boldsymbol\phi(\mathbf x)^\top\mathbf w\mathbf w^\top\boldsymbol\phi(\mathbf x')\big]=\boldsymbol\phi(\mathbf x)^\top\Sigma_p\boldsymbol\phi(\mathbf x')=k(\mathbf x,\mathbf x').$$

再任取有限个输入点 $\mathbf x_1,\ldots,\mathbf x_n$，函数值向量 $\mathbf f=\Phi^\top\mathbf w$ 是高斯向量 $\mathbf w$ 的线性变换，所以服从联合高斯，均值为 $\mathbf 0$、协方差为 $\Phi^\top\Sigma_p\Phi=K$。也就是说，**任意有限个函数值都服从联合高斯分布，其均值和协方差分别由均值函数与核函数决定**。把这一点抽象出来，就是高斯过程的定义。

**高斯过程是随机变量的集合，其中任意有限个服从联合高斯分布。** 它由均值函数 $m(\mathbf x)$ 与协方差函数（核）$k(\mathbf x,\mathbf x')$ 完全指定，记

$$f(\mathbf x)\sim\mathcal{GP}\big(m(\mathbf x),\,k(\mathbf x,\mathbf x')\big) \tag{2.13}$$

实际中常取 $m\equiv0$（非零均值在 2.7 节处理），这与上面权重先验均值为零对应。函数空间视角的推广在于：不再要求先写出有限维的 $\boldsymbol\phi(\mathbf x)$ 与 $\mathbf w$，而是直接指定 $m(\mathbf x)$ 与 $k(\mathbf x,\mathbf x')$。最常用的核是平方指数（SE）核，它不是从某个有限维特征推出来的，而是一个直接选定的协方差函数（对应无穷维特征空间）：

$$k(\mathbf x,\mathbf x')=\sigma_f^2\exp\!\left(-\frac{|\mathbf x-\mathbf x'|^2}{2\ell^2}\right) \tag{2.14}$$

$\sigma_f^2$ 是信号方差（函数值偏离均值的典型幅度），$\ell$ 是长度尺度（函数变化快慢的尺度）：输入距离远小于 $\ell$ 时协方差接近 $\sigma_f^2$，函数值强相关；距离远大于 $\ell$ 时协方差趋于 0，函数值近乎独立。SE 核对应的样本函数无穷次可微，非常光滑。

先验图景：从先验抽函数，就是在任意一组输入点上抽多元高斯向量。没有数据时，函数在各处均值为 0、方差 $\sigma_f^2$，相邻位置相关——抽出的曲线在 0 附近光滑起伏。

### 从先验到后验：高斯条件分布

训练函数值 $\mathbf f=(f(\mathbf x_1),\dots,f(\mathbf x_n))^\top$ 与测试函数值 $\mathbf f_*$（$n_*$ 个测试点）的联合先验可以直接从权重空间推出。把训练与测试特征并排 $\Phi_{\mathrm{all}}=[\Phi\ \ \Phi_*]$，则 $[\mathbf f;\mathbf f_*]=[\Phi^\top;\Phi_*^\top]\mathbf w$ 仍是 $\mathbf w$ 的线性变换，联合高斯，协方差分块乘开为

$$\operatorname{cov}\begin{bmatrix}\mathbf f\\ \mathbf f_*\end{bmatrix}=\begin{bmatrix}\Phi^\top\\ \Phi_*^\top\end{bmatrix}\Sigma_p\begin{bmatrix}\Phi & \Phi_*\end{bmatrix}=\begin{bmatrix}\Phi^\top\Sigma_p\Phi & \Phi^\top\Sigma_p\Phi_*\\ \Phi_*^\top\Sigma_p\Phi & \Phi_*^\top\Sigma_p\Phi_*\end{bmatrix}=\begin{bmatrix}K & K_*\\ K_*^\top & K_{**}\end{bmatrix}.$$

其中 $K\in\mathbb R^{n\times n}$ 是训练点彼此的核矩阵，$K_*\in\mathbb R^{n\times n_*}$ 是训练点与测试点的核矩阵（$(K_*)_{ij}=k(\mathbf x_i,\mathbf x_{*j})$），$K_{**}\in\mathbb R^{n_*\times n_*}$ 是测试点彼此的核矩阵。于是

$$\begin{bmatrix}\mathbf f\\ \mathbf f_*\end{bmatrix}\sim\mathcal N\!\left(\mathbf 0,\ \begin{bmatrix}K & K_*\\ K_*^\top & K_{**}\end{bmatrix}\right) \tag{2.15}$$

只有一个测试点时，$K_*$ 退化为列向量 $\mathbf k_*$，$K_{**}$ 退化为标量 $k_{**}$。

观测 $\mathbf y=\mathbf f+\boldsymbol\varepsilon$，$\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\sigma_n^2 I)$ 且与函数值独立。逐块算协方差：$\operatorname{cov}(\mathbf y)=\operatorname{cov}(\mathbf f+\boldsymbol\varepsilon)=K+\sigma_n^2 I$（交叉项因独立为零）；$\operatorname{cov}(\mathbf y,\mathbf f_*)=\operatorname{cov}(\mathbf f,\mathbf f_*)+\operatorname{cov}(\boldsymbol\varepsilon,\mathbf f_*)=K_*$；$\operatorname{cov}(\mathbf f_*)=K_{**}$。所以 $\mathbf y$ 与 $\mathbf f_*$ 的联合分布为

$$\begin{bmatrix}\mathbf y\\ \mathbf f_*\end{bmatrix}\sim\mathcal N\!\left(\mathbf 0,\ \begin{bmatrix}K+\sigma_n^2 I & K_*\\ K_*^\top & K_{**}\end{bmatrix}\right) \tag{2.16}$$

噪声只出现在左上块，因为只有训练观测 $\mathbf y$ 含噪声，要预测的 $\mathbf f_*$ 是无噪声的真实函数值。

#### 分块高斯条件公式的证明

剩下只需对联合高斯做条件化。先把条件公式本身证出来。设一般地

$$\begin{bmatrix}\mathbf a\\ \mathbf b\end{bmatrix}\sim\mathcal N\!\left(\mathbf 0,\ \begin{bmatrix}A & C\\ C^\top & B\end{bmatrix}\right),$$

即 $\operatorname{cov}(\mathbf a)=A$、$\operatorname{cov}(\mathbf a,\mathbf b)=C$、$\operatorname{cov}(\mathbf b,\mathbf a)=C^\top$、$\operatorname{cov}(\mathbf b)=B$。构造残差

$$\mathbf e=\mathbf b-C^\top A^{-1}\mathbf a.$$

它与 $\mathbf a$ 的协方差为

$$\operatorname{cov}(\mathbf e,\mathbf a)=\operatorname{cov}(\mathbf b,\mathbf a)-C^\top A^{-1}\operatorname{cov}(\mathbf a,\mathbf a)=C^\top-C^\top A^{-1}A=\mathbf 0.$$

$\mathbf e$ 与 $\mathbf a$ 联合高斯（都是 $[\mathbf a;\mathbf b]$ 的线性变换）且协方差为零，所以二者独立。把 $\mathbf b$ 改写为 $\mathbf b=C^\top A^{-1}\mathbf a+\mathbf e$：给定 $\mathbf a$ 后第一项是已知常数，第二项 $\mathbf e$ 与 $\mathbf a$ 独立、分布不变。因此 $\mathbb E[\mathbf b\mid\mathbf a]=C^\top A^{-1}\mathbf a$，$\operatorname{cov}(\mathbf b\mid\mathbf a)=\operatorname{cov}(\mathbf e)$。

再算 $\operatorname{cov}(\mathbf e)$。记 $L=C^\top A^{-1}$，则 $\mathbf e=\mathbf b-L\mathbf a$。这一步展开来自协方差定义：记去中心后的向量 $\tilde{\mathbf a}=\mathbf a-\mathbb E[\mathbf a]$、$\tilde{\mathbf b}=\mathbf b-\mathbb E[\mathbf b]$，则 $\mathbf e-\mathbb E[\mathbf e]=\tilde{\mathbf b}-L\tilde{\mathbf a}$，于是

$$\operatorname{cov}(\mathbf e)=\mathbb E\big[(\tilde{\mathbf b}-L\tilde{\mathbf a})(\tilde{\mathbf b}-L\tilde{\mathbf a})^\top\big].$$

把外积展开（注意 $(L\tilde{\mathbf a})^\top=\tilde{\mathbf a}^\top L^\top$），再逐项取期望，就得到与标量公式 $\operatorname{Var}(X-Y)=\operatorname{Var}(X)-\operatorname{Cov}(X,Y)-\operatorname{Cov}(Y,X)+\operatorname{Var}(Y)$ 完全平行的展开：

$$\operatorname{cov}(\mathbf e)=\operatorname{cov}(\mathbf b-L\mathbf a)=\operatorname{cov}(\mathbf b)-\operatorname{cov}(\mathbf b,L\mathbf a)-\operatorname{cov}(L\mathbf a,\mathbf b)+\operatorname{cov}(L\mathbf a).$$

两个交叉项为负号，是因为 $\mathbf e=\mathbf b-L\mathbf a$ 第二项带负号；最后一项为正号，是因为 $(-L\mathbf a)(-L\mathbf a)^\top$ 两个负号抵消。常数矩阵从协方差中提出时位置不同、转置不同：$\operatorname{cov}(\mathbf b,L\mathbf a)=\operatorname{cov}(\mathbf b,\mathbf a)L^\top$，$\operatorname{cov}(L\mathbf a,\mathbf b)=L\operatorname{cov}(\mathbf a,\mathbf b)$，$\operatorname{cov}(L\mathbf a)=L\operatorname{cov}(\mathbf a)L^\top$。代入已知块得

$$\operatorname{cov}(\mathbf e)=B-C^\top L^\top-LC+LAL^\top.$$

其中 $L^\top=(C^\top A^{-1})^\top=(A^{-1})^\top C=A^{-1}C$，最后一步用了 $A=\operatorname{cov}(\mathbf a)$ 对称、对称矩阵的逆也对称。逐项代入：

$$\operatorname{cov}(\mathbf e)=B-C^\top A^{-1}C-C^\top A^{-1}C+C^\top A^{-1}AA^{-1}C=B-C^\top A^{-1}C,$$

因为最后一项中 $A^{-1}A=I$，它与一个负项抵消。直观上，$B$ 是 $\mathbf b$ 原本的协方差，$C^\top A^{-1}C$ 是能被 $\mathbf a$ 线性解释掉的部分，相减即残差还剩的不确定性。于是分块高斯条件公式成立：

$$\mathbf b\mid\mathbf a\sim\mathcal N\big(C^\top A^{-1}\mathbf a,\ B-C^\top A^{-1}C\big).$$

把它用到式 (2.16)：取 $\mathbf a=\mathbf y$、$\mathbf b=\mathbf f_*$、$A=K+\sigma_n^2 I$、$C=K_*$、$B=K_{**}$，得到多测试点后验

$$\mathbf f_*\mid X,\mathbf y,X_*\sim\mathcal N\Big(K_*^\top\big(K+\sigma_n^2 I\big)^{-1}\mathbf y,\ K_{**}-K_*^\top\big(K+\sigma_n^2 I\big)^{-1}K_*\Big).$$

单测试点时 $K_*$ 换成 $\mathbf k_*$、$K_{**}$ 换成 $k_{**}$，即后验均值与方差：

$$\bar f_*=\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf y \tag{2.17}$$

$$\mathbb V[f_*]=k_{**}-\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_* \tag{2.18}$$

与式 (2.12) 完全相同——两个视角殊途同归，这不是巧合，而是同一模型的两种算法。

读法：

- **预测均值是训练观测的线性组合** $\bar f_*=\mathbf k_*^\top\boldsymbol\alpha$，其中 $\boldsymbol\alpha=(K+\sigma_n^2 I)^{-1}\mathbf y$ 只算一次；权重由测试点与各训练点的核相似度决定，离得越近权重越大（但 2.6 节会看到权重可为负）。
- **预测方差 = 先验方差 − 数据解释掉的部分**。在训练点附近第二项大，方差小；远离所有数据时 $\mathbf k_*\to\mathbf 0$，均值回到先验均值 0、方差回到先验方差 $\sigma_f^2$。方差不依赖 $\mathbf y$ 的取值，只依赖输入位置与超参数——这是高斯条件分布的普遍性质，也意味着可以预先规划「在哪里采样最能降不确定性」。
- 无噪声极限 $\sigma_n\to0$ 时，后验均值在训练点处精确穿过观测（插值），方差在训练点处为 0。

### 算法 2.1：用 Cholesky 分解计算

直接求逆 $K+\sigma_n^2 I$ 数值不稳定且浪费。标准做法（原书算法 2.1）：

1. 计算 $K$，作 Cholesky 分解 $K+\sigma_n^2 I=LL^\top$；
2. 解三角系统得 $\boldsymbol\alpha=(K+\sigma_n^2 I)^{-1}\mathbf y$（两次三角回代）；
3. 预测均值 $\bar f_*=\mathbf k_*^\top\boldsymbol\alpha$；
4. 解 $\mathbf v=L^{-1}\mathbf k_*$，预测方差 $\mathbb V[f_*]=k_{**}-\mathbf v^\top\mathbf v$；
5. 对数边缘似然 $\log p(\mathbf y\mid X)=-\frac12\mathbf y^\top\boldsymbol\alpha-\sum_i\log L_{ii}-\frac n2\log 2\pi$。

复杂度：Cholesky 是 $O(n^3/3)$，存储 $O(n^2)$；算好 $\boldsymbol\alpha$ 后每个测试点的均值是 $O(n)$，方差是 $O(n^2)$。$n$ 到几万量级时 $O(n^3)$ 成为瓶颈，需要稀疏近似等方法（原书第 8 章）。

### 3 点例子（SE 核）

取 $\sigma_f=1$、$\ell=1$、$\sigma_n=0.3$，同 3 点：

$$K=\begin{bmatrix}1&0.6065&0.1353\\0.6065&1&0.6065\\0.1353&0.6065&1\end{bmatrix},\qquad \boldsymbol\alpha=(-0.6627,\,-1.0111,\,2.4798)^\top,\qquad \log p(\mathbf y\mid X)=-5.289.$$

| $x_*$ | $-1$ | $0$ | $0.5$ | $1$ | $2$ |
|---|---|---|---|---|---|
| $\bar f_*$ | $-0.940$ | $0.091$ | $1.081$ | $1.777$ | $1.360$ |
| $\mathbb V[f_*]$ | $0.078$ | $0.074$ | $0.077$ | $0.078$ | $0.599$ |

在训练点附近均值贴近观测但不穿过（噪声 $\sigma_n=0.3$ 允许偏离），方差压到约 $0.08$；到 $x_*=2$，均值被拉回向 0、方差涨到 $0.60$，向先验 $(0,1)$ 回归的趋势已经明显。

再用同一组数核对一遍条件化公式的每一步：取 $\sigma_n=1$（其余不变），$K$ 同上，测试点 $x_*=2$ 的核向量为 $\mathbf k_*=(k(-1,2),k(0,2),k(1,2))^\top=(0.0111,0.1353,0.6065)^\top$。解 $(K+I)\boldsymbol\alpha=\mathbf y$ 得 $\boldsymbol\alpha\approx(-0.5215,-0.1716,1.0873)^\top$，于是 $\bar f_*=\mathbf k_*^\top\boldsymbol\alpha\approx0.6305$，$\mathbb V[f_*]=1-\mathbf k_*^\top(K+I)^{-1}\mathbf k_*\approx0.8146$（与 2.3 节扫描表中 $\sigma_n=1$ 一行一致）。$\mathbf k_*$ 中离测试点最近的 $x=1$ 对应分量最大，预测主要受该训练点影响；但 $x_*=2$ 已在训练范围之外且观测带噪声，后验方差仍保留了先验方差 $1$ 的大部分。

## 2.3 超参数变化的影响

核与噪声里的 $\sigma_f$、$\ell$、$\sigma_n$ 叫**超参数** $\boldsymbol\theta$。它们不由后验推断（本章范围内），但深刻改变模型行为。用同一 3 点例子扫描（$\sigma_f=1$ 除外）：

| $\ell$ | $\sigma_n$ | $\sigma_f$ | $\bar f(0.5)$ | $\bar f(2)$ | $\mathbb V[f(2)]$ | $\log p(\mathbf y\mid X)$ |
|---|---|---|---|---|---|---|
| 0.3 | 0.3 | 1 | 0.457 | 0.007 | 1.000 | $-5.180$ |
| 1 | 0.3 | 1 | 1.081 | 1.360 | 0.599 | $-5.289$ |
| 3 | 0.3 | 1 | 0.853 | 2.087 | 0.159 | $-10.267$ |
| 1 | 0.05 | 1 | 1.137 | 1.592 | 0.522 | $-5.447$ |
| 1 | 1 | 1 | 0.639 | 0.630 | 0.815 | $-5.048$ |
| 1 | 0.3 | 2 | 1.126 | 1.528 | 2.176 | $-5.152$ |

逐个理解：

- **长度尺度 $\ell$**：$\ell$ 小，函数被假设为快速起伏，数据的影响范围窄，$x=2$ 处几乎回到先验（均值 0.007、方差 1.000）；$\ell$ 大，函数被假设为近乎直线，外推自信（$\bar f(2)=2.087$、方差只有 0.159），但边缘似然 $-10.267$ 明显更差——3 个点并不支持这么强的光滑假设，数据在「惩罚」它。
- **噪声 $\sigma_n$**：$\sigma_n$ 小，后验紧贴数据；$\sigma_n$ 大，后验把观测当噪声打折，均值整体收缩、方差变大。注意 $\sigma_n=1$ 时边缘似然反而最高（$-5.048$）：只有 3 个点时，「大部分是噪声」也是自洽解释——这正是边缘似然做模型选择时要面对的真实歧义，数据多了才会分辨。
- **信号方差 $\sigma_f$**：决定先验幅度与远离数据时的不确定性上限；$\sigma_f=2$ 时 $\mathbb V[f(2)]=2.176$，向 $\sigma_f^2=4$ 回归。

关键歧义：**短 $\ell$ + 低噪声**与**长 $\ell$ + 高噪声**可以拟合同样的数据，前者说函数本身崎岖，后者说函数光滑但观测吵。区分靠边缘似然（2.7.1 与第 5 章）：它自动平衡拟合与复杂度，不需要额外验证集。

## 2.4 回归的决策理论

预测分布 $p(y_*\mid\mathbf x_*,X,\mathbf y)$ 是全部信息；若最终必须报一个数 $\hat y$，报什么取决于损失函数 $L(y_*,\hat y)$。最优决策是最小化后验期望损失：

$$\hat y=\arg\min_{\hat y}\int L(y_*,\hat y)\,p(y_*\mid\mathbf x_*,X,\mathbf y)\,dy_* \tag{2.19}$$

- **平方损失** $L=(y_*-\hat y)^2$：期望损失 $=\mathbb V[y_*]+(\mathbb E[y_*]-\hat y)^2$，在 $\hat y=\mathbb E[y_*]$（后验均值）处最小，最小期望损失等于后验方差。用 2.1 的例子：$x_*=2$ 处 $f_*\sim\mathcal N(2.25,\,19/12)$，报 2.25 的期望平方损失是 $19/12\approx1.58$；报别的数只会更大。
- **绝对损失** $L=|y_*-\hat y|$：最优是后验**中位数**。高斯分布均值 = 中位数，所以本章两者相同；但预测分布非高斯时（分类、非高斯似然）必须区分。
- **0–1 型/区间损失**：关心「是否落在容差内」时，最优预测是后验密度最高处附近（众数方向），与均值可能不同。

要点：**先算预测分布，再按损失做决策**，不要把「预测」等同于「报均值」。不确定性大的地方，均值可能是一个本身并不太可能取到的值，决策层要意识到这一点。

## 2.5 应用例子：机器人臂逆动力学

原书用 SARCOS 七自由度机器人臂的逆动力学做实证：输入是关节位置、速度、加速度（21 维），输出是关节力矩，任务是学「想这样动，需要多大力」。这类例子说明 GP 回归的实际用法要点：

- **多维输入**：SE 核用欧氏距离 $|\mathbf x-\mathbf x'|$，各维先标准化到可比尺度；更细的做法是每维一个长度尺度（ARD，自动相关性判定），无关维度会被学到大 $\ell$ 而自动忽略（第 5 章）。
- **与神经网络等方法对比**：在该基准上 GP 的预测误差与当时最好的方法相当，且额外给出校准的不确定性——控制场景里「知道自己不知道」和预测准同样重要。
- **数据规模**：原书用了上万量级样本做子集训练，$O(n^3)$ 的代价在真实应用里立刻显现，这也是后续稀疏方法存在的理由。

对大地电磁的类比：把「输入 = 测点位置/频率/电导率参数，输出 = 视电阻率/相位」看成回归，GP 代理模型（如 NI-RB 里对 POD 系数做的 GP）正是这一节的用法；不确定性还能指导下一步在哪里加密采样。

## 2.6 平滑、权重函数与等效核

预测均值是观测的线性组合 $\bar f(\mathbf x_*)=\sum_i w_i(\mathbf x_*)\,y_i$，权重向量

$$\mathbf w(\mathbf x_*)=\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_* \tag{2.20}$$

叫**等效核**（equivalent kernel）：它把 GP 回归和经典核平滑（Nadaraya–Watson 等）联系起来，但有本质区别：

- 经典核平滑的权重非负、和为 1，是「局部加权平均」；GP 的等效核权重**可以为负**，和也不必为 1。负瓣的作用是去卷积式的锐化：抵消邻居带来的平滑偏差。
- 噪声越大，等效核越宽越平、权重和越小于 1（向先验均值收缩）；噪声越小，等效核越集中在测试点自身。

3 点例子在 $x_*=0$ 处的等效核权重（SE 核 $\ell=1$、$\sigma_f=1$）：

| $\sigma_n$ | $w(-1)$ | $w(0)$ | $w(1)$ | 权重和 |
|---|---|---|---|---|
| 0.05 | 0.004 | 0.993 | 0.004 | 1.001 |
| 0.3 | 0.091 | 0.816 | 0.091 | 0.998 |
| 1 | 0.172 | 0.396 | 0.172 | 0.739 |

$\sigma_n=1$ 时权重和只有 0.739，剩下 0.261 的「权重」给了先验均值 0——收缩在权重语言下就是这么回事。数据密集且规则时，等效核趋于一个平移不变的平滑核，其宽度由 $\ell$ 与 $\sigma_n/\sigma_f$ 共同决定；这解释了 GP 后验均值为什么看起来像「自适应带宽的平滑」。

## 2.7 引入显式基函数

零均值 GP 在远离数据时回到 0，这对有全局趋势的数据（例如视电阻率随频率的系统性变化）不合适。把均值写成显式基函数的线性组合：

$$f(\mathbf x)=\mathbf h(\mathbf x)^\top\boldsymbol\beta+g(\mathbf x),\qquad g\sim\mathcal{GP}(0,k) \tag{2.21}$$

$\mathbf h(\mathbf x)$ 是 $p$ 个基函数（如常数、线性项），$\boldsymbol\beta$ 是系数。两种处理：

- **$\boldsymbol\beta$ 固定**（如最小二乘估好）：等价于非零均值 GP，预测式把 $\mathbf y$ 换成残差 $\mathbf y-H^\top\boldsymbol\beta$ 再加回 $\mathbf h_*^\top\boldsymbol\beta$。简单，但忽略了 $\boldsymbol\beta$ 的不确定性，方差偏小。
- **$\boldsymbol\beta$ 放高斯先验并积分掉**（泛克里金 / universal kriging）：预测均值与方差为

$$\bar f_*=\mathbf h_*^\top\bar{\boldsymbol\beta}+\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\left(\mathbf y-H^\top\bar{\boldsymbol\beta}\right) \tag{2.22}$$

$$\mathbb V[f_*]=k_{**}-\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_*+\mathbf r^\top\left(H\left(K+\sigma_n^2 I\right)^{-1}H^\top\right)^{-1}\mathbf r,\quad \mathbf r=\mathbf h_*-H\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_* \tag{2.23}$$

其中 $H$ 是 $p\times n$ 基函数矩阵（每列 $\mathbf h(\mathbf x_i)$），$\bar{\boldsymbol\beta}$ 是广义最小二乘估计。方差多出的最后一项正是 $\boldsymbol\beta$ 不确定性的代价：离数据越远，趋势外推越不可靠，这一项越大。当先验方差 $\to\infty$（对 $\boldsymbol\beta$ 无信息）时得到上式；有限先验时它与「把基函数并入核」$k'(\mathbf x,\mathbf x')=k(\mathbf x,\mathbf x')+\mathbf h(\mathbf x)^\top B\,\mathbf h(\mathbf x')$ 等价——显式基函数和核是同一件事的两种写法。

### 2.7.1 边缘似然

把函数值积分掉，观测的边缘分布是 $\mathbf y\sim\mathcal N(\mathbf 0,K+\sigma_n^2 I)$，对数边缘似然

$$\log p(\mathbf y\mid X,\boldsymbol\theta)=-\frac12\mathbf y^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf y-\frac12\log\left|K+\sigma_n^2 I\right|-\frac n2\log 2\pi \tag{2.24}$$

三项读法：第一项奖励拟合（数据在模型下越不意外越好），第二项惩罚复杂度（模型能表达的函数集合越大，行列式越大、罚得越重），第三项是常数。**拟合与复杂度的平衡自动发生**，这就是贝叶斯模型选择不需要验证集的原因，也是选超参数 $\boldsymbol\theta=(\sigma_f,\ell,\sigma_n)$ 的依据：最大化式 (2.24)（第 5 章给出梯度与优化细节）。2.3 节表格里 $\ell=3$ 的边缘似然明显更低，就是第二项在起作用。

## 2.8 历史与相关工作

要点速记：GP 回归与克里金（kriging）是同一方法在地统计学中的名字，源于矿产储量估计——与地球物理同源。权重空间的贝叶斯线性模型、核技巧、等效核分析分别来自统计学、机器学习与信号处理传统，原书把它们统一在「高斯条件分布」这一条线上。理解这条线，比记住每个公式更重要：**本章所有公式都是高斯先验 + 高斯似然 + 条件化**。

## 2.9 练习（自拟，附思路）

1. **维度检查**：写出式 (2.17)(2.18) 中每个矩阵/向量的维度，并说明 $\mathbf k_*^\top(K+\sigma_n^2 I)^{-1}\mathbf y$ 为什么是标量。思路：$\mathbf k_*$ 是 $n\times1$，逆矩阵 $n\times n$，$\mathbf y$ 是 $n\times1$。
2. **无噪声插值**：证明 $\sigma_n\to0$ 时 $\bar f(\mathbf x_i)=y_i$、$\mathbb V[f(\mathbf x_i)]=0$。思路：$x_*=x_i$ 时 $\mathbf k_*$ 是 $K$ 的第 $i$ 列，$\mathbf k_*^\top K^{-1}$ 是第 $i$ 个单位向量。
3. **远场回归**：SE 核下 $|\mathbf x_*|\to\infty$ 时预测分布趋于什么？与二次特征核 $1+xx'+(xx')^2$ 对比，说明核决定外推。思路：SE 的 $\mathbf k_*\to\mathbf 0$；多项式核的 $k_{**}$ 随 $x_*^4$ 增长。
4. **等效核收缩**：用 2.6 节表格解释 $\sigma_n$ 增大时权重和为什么小于 1。思路：剩余权重给了先验均值。
5. **边缘似然**：解释式 (2.24) 中 $\ell\to0$ 与 $\ell\to\infty$ 时两项各如何变化，为什么最优 $\ell$ 在中间。思路：$\ell\to0$ 时 $K\to\sigma_f^2 I$，模型退化为独立噪声；$\ell\to\infty$ 时 $K$ 趋于秩 1，行列式项与拟合项同时恶化。

## 全章速查

$$\bar f_*=\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf y,\qquad \mathbb V[f_*]=k_{**}-\mathbf k_*^\top\left(K+\sigma_n^2 I\right)^{-1}\mathbf k_*$$

- 权重空间与函数空间等价，核技巧是桥梁；计算代价 $O(n^3)$。
- 后验精度 = 数据精度 + 先验精度；预测方差只依赖输入位置，不依赖观测值。
- 超参数 $(\sigma_f,\ell,\sigma_n)$ 决定光滑度、幅度与噪声解释，歧义靠边缘似然分辨。
- 预测给分布，报数靠决策理论：平方损失取均值，绝对损失取中位数。
- 等效核权重可为负、和可小于 1；显式基函数处理全局趋势，积分掉系数要多付一项方差。

## 与大地电磁的连接

- **代理模型**：NI-RB 等方法把正演响应降维后，对 POD 系数用 GP 回归，用的就是式 (2.17)(2.18)；Sobol 敏感性分析依赖 GP 后验的解析结构。
- **反演先验**：贝叶斯反演中电导率模型的先验协方差就是核——选 $\ell$ 等于假设电性结构的相关尺度，选 $\sigma_f$ 等于假设异常幅度；后验方差图告诉你哪里被数据约束、哪里只是先验在说话。
- **数据去噪与插值**：时域/频域曲线平滑、缺测点补全都可看成 GP 回归，等效核视角能解释平滑的偏差与收缩。

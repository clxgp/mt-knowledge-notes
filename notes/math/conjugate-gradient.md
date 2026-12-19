# 共轭梯度法：从二次泛函到预条件改进

> 本章把共轭梯度法（Conjugate Gradient, CG，Hestenes 与 Stiefel 于 1952 年提出）从零推导一遍，再在此基础上剖析它的主要改进：预条件、非线性推广、不对称/不定问题的变体、数值稳定性与矩阵自由实现，最后落到大地电磁反演。写法按初学者路线：每个公式先解释符号，再给分量（求和）形式与维度核对，关键步骤配手算数字；全部演示代码在 [conjugate_gradient_examples.py](../examples/conjugate_gradient_examples.py)（只依赖 numpy 与 matplotlib），图在 `assets/` 目录下，文中所有数值输出都来自实际运行。

## 初学者路线与符号表

### 阅读顺序与前置知识

只需要三样前置知识：**向量内积与正交**（$\mathbf u^T\mathbf v=\sum_i u_iv_i$，等于零叫正交）、**矩阵乘向量**（$(\mathbf A\mathbf x)_i=\sum_jA_{ij}x_j$，第 $i$ 行与 $\mathbf x$ 做内积）、**一元求导**（抛物线 $\varphi(\alpha)$ 的极小点在 $\varphi'(\alpha)=0$ 处）。特征值、条件数这些概念在用到时现场解释。

建议顺序：先读「一句话主线」，再按 1→6 节顺序读，其中第 6 节的手算例子建议拿纸跟着算；第 7 节讲收敛速度为什么这样，第 8 节是改进方法剖析，第 9 节把方法放回大地电磁反演。每节末尾的代码实操建议亲手运行，改一个数字再看输出变化。

全章反复出现一个动作：**把矩阵公式翻译成分量求和形式**。约定：等式左边出现的指标叫**自由指标**（决定这是哪一个分量），只在求和号里出现、被加掉的指标叫**哑指标**。例如 $y_i=\sum_jA_{ij}x_j$ 中 $i$ 是自由指标，$j$ 是哑指标。维度核对就是检查自由指标的取值范围是否与左边向量的长度一致。

### 符号表

| 符号 | 含义 | 维度/形状 |
|---|---|---|
| $\mathbf A$ | 系数矩阵，要求对称正定 | $n\times n$ |
| $\mathbf b$ | 右端向量 | $\mathbb R^n$ |
| $\mathbf x,\mathbf x_k,\mathbf x^*$ | 未知向量、第 $k$ 步近似解、精确解 | $\mathbb R^n$ |
| $\mathbf r_k=\mathbf b-\mathbf A\mathbf x_k$ | 第 $k$ 步残差，等于负梯度 | $\mathbb R^n$ |
| $\mathbf p_k$ | 第 $k$ 步搜索方向 | $\mathbb R^n$ |
| $\alpha_k$ | 沿 $\mathbf p_k$ 的步长（标量） | 实数 |
| $\beta_k$ | 构造新方向时旧方向的权重（标量） | 实数 |
| $\Phi(\mathbf x)$ | 二次泛函 $\frac12\mathbf x^T\mathbf A\mathbf x-\mathbf b^T\mathbf x$ | 标量 |
| $\langle\mathbf f,\mathbf g\rangle$ | 内积，书中约定对第一个变量线性 | 标量 |
| $\mathbf A^a$ | 伴随矩阵，等于共轭转置 $\mathbf A^H$ | 与 $\mathbf A$ 转置同形 |
| $\lambda_i$，$\kappa$ | $\mathbf A$ 的特征值、条件数 $\lambda_{\max}/\lambda_{\min}$ | 正实数 |
| $\lVert\mathbf e\rVert_A$ | $A$-范数 $\sqrt{\mathbf e^T\mathbf A\mathbf e}$ | 非负实数 |
| $\mathcal K_k$ | Krylov 子空间 $\mathrm{span}\{\mathbf r_0,\mathbf A\mathbf r_0,\dots,\mathbf A^{k-1}\mathbf r_0\}$ | $\mathbb R^n$ 的子空间 |
| $\mathbf M$，$\mathbf z_k=\mathbf M^{-1}\mathbf r_k$ | 预条件矩阵、预条件后的残差 | $n\times n$，$\mathbb R^n$ |
| $\mathbf J$，$\mathbf m$ | 大地电磁反演的雅可比矩阵、模型参数 | $N_d\times N_m$，$\mathbb R^{N_m}$ |

## 一句话主线

$$
\boxed{\;\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf p_k,\qquad
\mathbf p_{k+1}=\mathbf r_{k+1}+\beta_k\mathbf p_k\;}
$$

解方程 $\mathbf A\mathbf x=\mathbf b$ 被改写成极小化一个二次泛函；每一步沿一个方向 $\mathbf p_k$ 走到该方向上的最优点（步长 $\alpha_k$），再把新残差与旧方向按权重 $\beta_k$ 混合成新方向。混合的目的是让新方向与所有旧方向 **$A$-共轭**，即在被 $\mathbf A$ 拉伸过的几何里正交，于是走过最优点的方向永远不需要回头修正。每步只需一次矩阵乘向量 $\mathbf A\mathbf p_k$，从不求逆，也不需要把 $\mathbf A$ 显式组装出来。

先分清三个容易混的量：

- **残差** $\mathbf r_k=\mathbf b-\mathbf A\mathbf x_k$：方程没满足的程度，可以直接算；
- **误差** $\mathbf e_k=\mathbf x^*-\mathbf x_k$：与精确解的距离，通常算不出来（算得出就不用迭代了）；
- **梯度** $\nabla\Phi(\mathbf x_k)=-\mathbf r_k$：泛函在当前点的最速上升方向，残差就是最速下降方向。

## 1 问题设定：什么样的方程能用 CG

### 1.1 对称正定是入场券

CG 要求系数矩阵 $\mathbf A\in\mathbb R^{n\times n}$ 满足两条：

1. **对称**：$\mathbf A^T=\mathbf A$，即分量形式 $A_{ij}=A_{ji}$；
2. **正定**：对一切非零向量 $\mathbf x$，都有 $\mathbf x^T\mathbf A\mathbf x>0$。分量形式是 $\sum_{i,j}x_iA_{ij}x_j>0$，自由指标没有（结果是标量），$i,j$ 都是哑指标。

正定等价于全部特征值为正。直观上，正定保证二次泛函 $\Phi$ 是开口向上的碗（每个方向都向上弯），极小点唯一存在；若某个特征值为负，泛函在该方向上向下弯，没有极小点；若特征值为零，碗底是一条平坦的谷线，极小点不唯一。

**例子（贯穿全章的手算例子）**：取

$$
\mathbf A=\begin{bmatrix}4&1\\1&3\end{bmatrix},\qquad
\mathbf b=\begin{bmatrix}1\\2\end{bmatrix}.
$$

对称性显然。正定性可以配方验证：对 $\mathbf x=(x_1,x_2)^T$，

$$
\mathbf x^T\mathbf A\mathbf x=4x_1^2+2x_1x_2+3x_2^2
=4\left(x_1+\frac{x_2}{4}\right)^2+\frac{11}{4}x_2^2>0
\quad(\mathbf x\ne\mathbf 0),
$$

两个平方项同时为零只能是 $x_2=0$ 且 $x_1=0$。特征值是 $(7\pm\sqrt5)/2\approx4.618$ 与 $2.382$，条件数 $\kappa=4.618/2.382\approx1.939$，很温和。精确解 $\mathbf x^*=(1/11,\,7/11)^T\approx(0.0909,\,0.6364)^T$，后面手算会两步到达它。

为什么不直接求逆 $\mathbf x=\mathbf A^{-1}\mathbf b$？三维大地电磁反演里未知数动辄 $10^5$–$10^6$，稠密求逆的计算量与存储都是 $O(n^3)$ 与 $O(n^2)$，且逆矩阵一般是稠密的，原来的稀疏结构全部丢失。迭代法只要求能算 $\mathbf A$ 乘向量：$\mathbf A$ 稀疏时一次乘法很便宜，甚至可以像第 8.5 节那样根本不组装 $\mathbf A$，只提供乘法规则。

### 1.2 一般方程先变成自伴正定问题

教材里原方程未必对称。书中的处理是先定义内积与伴随：离散系统里

$$
\langle\mathbf f,\mathbf g\rangle=\sum_{i=1}^{n}f_ig_i^*,\qquad
\langle\mathbf A\mathbf f,\mathbf g\rangle=\langle\mathbf f,\mathbf A^a\mathbf g\rangle,
$$

其中星号是复共轭，$\mathbf A^a=(\mathbf A^*)^T$ 就是共轭转置。注意这个内积对**第一个**变量线性、对第二个变量共轭线性，与许多数学教材的约定相反，但只要全程一致，结论不变。

对一般方程 $\mathbf A\mathbf x=\mathbf b$（$\mathbf A$ 可以是 $m\times n$），考虑最小二乘泛函 $\frac12\lVert\mathbf A\mathbf x-\mathbf b\rVert^2$，它的极小点满足正规方程

$$
\mathbf B\mathbf x=\mathbf c,\qquad
\mathbf B=\mathbf A^a\mathbf A,\quad \mathbf c=\mathbf A^a\mathbf b.
$$

维度核对：$\mathbf A$ 是 $m\times n$，$\mathbf A^a$ 是 $n\times m$，所以 $\mathbf B$ 是 $n\times n$ 方阵，$\mathbf c$ 长 $n$，与 $\mathbf x$ 一致。$\mathbf B$ 自伴（$\mathbf B^a=\mathbf B$）是无条件的；正定则需要 $\mathbf A$ 列满秩，即 $\mathbf A\mathbf x=\mathbf 0$ 只在 $\mathbf x=\mathbf 0$ 时成立，否则 $\mathbf B$ 只是半正定。书中式 (11.50) 默认了列满秩。

一个重要警告：$\kappa(\mathbf B)=\kappa(\mathbf A)^2$，条件数被平方。原问题条件数 $10^4$ 时，正规方程就是 $10^8$。所以实际计算中很少显式形成 $\mathbf A^a\mathbf A$，而是用 CGLS、LSQR 这类隐式处理最小二乘的变体（第 8.3 节）。但若问题本身已经是自伴正定的——例如带正则化的 Gauss–Newton 正规方程——直接用 CG 就没有这个问题。

以下把 $\mathbf B,\mathbf c$ 重新记为 $\mathbf A,\mathbf b$，先在实数情形推导；复数 Hermitian 情形只需把转置换成共轭转置（第 8.4 节）。

## 2 二次泛函：解方程等于找碗底

### 2.1 泛函与梯度（分量求导）

定义

$$
\Phi(\mathbf x)=\frac12\mathbf x^T\mathbf A\mathbf x-\mathbf b^T\mathbf x
=\frac12\sum_{i,j}x_iA_{ij}x_j-\sum_i b_ix_i .
$$

对单个分量 $x_k$ 求偏导。第一项里 $x_k$ 出现两次：一次在 $i=k$ 的位置，一次在 $j=k$ 的位置，所以

$$
\frac{\partial\Phi}{\partial x_k}
=\frac12\sum_jA_{kj}x_j+\frac12\sum_ix_iA_{ik}-b_k.
$$

第二组求和把哑指标 $i$ 改名为 $j$，再用对称性 $A_{jk}=A_{kj}$，它与第一组完全相同，于是

$$
\frac{\partial\Phi}{\partial x_k}=\sum_jA_{kj}x_j-b_k=(\mathbf A\mathbf x)_k-b_k.
$$

自由指标是 $k$，所以梯度是长 $n$ 的向量：$\nabla\Phi(\mathbf x)=\mathbf A\mathbf x-\mathbf b=-\mathbf r$。极小点处梯度为零，即 $\mathbf A\mathbf x=\mathbf b$。**解方程与极小化 $\Phi$ 是同一件事**，残差就是负梯度。这一步也说明了对称性为什么不可少：若 $\mathbf A$ 不对称，上面两组求和不能合并，$\mathbf A\mathbf x-\mathbf b$ 就不是任何函数的梯度。

手算例子里 $\Phi(x_1,x_2)=\frac12(4x_1^2+2x_1x_2+3x_2^2)-x_1-2x_2$，梯度为 $(4x_1+x_2-1,\;x_1+3x_2-2)^T$，置零正是原方程组。

### 2.2 扰动展开：一次项是梯度，二次项是曲率

把 $\mathbf x$ 扰动 $\boldsymbol\delta$，泛函变化多少？先看复数自伴情形（书中写法）。泛函写成

$$
\Phi(\mathbf x)=\frac12\langle\mathbf B\mathbf x,\mathbf x\rangle
-\operatorname{Re}\langle\mathbf c,\mathbf x\rangle
+\frac12\langle\mathbf b,\mathbf b\rangle .
$$

代入 $\mathbf x+\boldsymbol\delta$，由 $\mathbf B(\mathbf x+\boldsymbol\delta)=\mathbf B\mathbf x+\mathbf B\boldsymbol\delta$ 和内积对两个变量的可加性，二次项展开为四项：

$$
\langle\mathbf B\mathbf x+\mathbf B\boldsymbol\delta,\,
\mathbf x+\boldsymbol\delta\rangle
=\langle\mathbf B\mathbf x,\mathbf x\rangle
+\langle\mathbf B\mathbf x,\boldsymbol\delta\rangle
+\langle\mathbf B\boldsymbol\delta,\mathbf x\rangle
+\langle\mathbf B\boldsymbol\delta,\boldsymbol\delta\rangle .
$$

中间两个交叉项互为共轭：由自伴性 $\langle\mathbf B\boldsymbol\delta,\mathbf x\rangle=\langle\boldsymbol\delta,\mathbf B\mathbf x\rangle$，再由内积的共轭对称性，它等于 $\overline{\langle\mathbf B\mathbf x,\boldsymbol\delta\rangle}$。记 $z=\langle\mathbf B\mathbf x,\boldsymbol\delta\rangle$，交叉项之和是 $z+\bar z=2\operatorname{Re}z$——这就是公式里 $\operatorname{Re}$ 的来源：$\Phi$ 是实值函数，交叉项必然以共轭对出现。线性项同理拆开，常数项不变，相减得

$$
\Phi(\mathbf x+\boldsymbol\delta)-\Phi(\mathbf x)
=\operatorname{Re}\langle\mathbf B\mathbf x-\mathbf c,\boldsymbol\delta\rangle
+\frac12\langle\mathbf B\boldsymbol\delta,\boldsymbol\delta\rangle .
$$

这是二次函数的**精确 Taylor 展开**：一次项系数对应梯度，二次项对应 Hessian，没有更高阶项。实数情形 $\operatorname{Re}$ 自动消失：

$$
\Phi(\mathbf x+\boldsymbol\delta)-\Phi(\mathbf x)
=(\mathbf A\mathbf x-\mathbf b)^T\boldsymbol\delta
+\frac12\boldsymbol\delta^T\mathbf A\boldsymbol\delta
=-\mathbf r^T\boldsymbol\delta+\frac12\boldsymbol\delta^T\mathbf A\boldsymbol\delta .
$$

读法：沿 $\boldsymbol\delta$ 移动，泛函先按斜率 $-\mathbf r^T\boldsymbol\delta$ 线性变化，再被曲率项 $\frac12\boldsymbol\delta^T\mathbf A\boldsymbol\delta>0$ 托住。CG 的每一步就是在这条抛物线上找最低点。

### 2.3 等高线是椭圆，误差用 $A$-范数量

令 $\mathbf e=\mathbf x-\mathbf x^*$，把扰动展开用在极小点 $\mathbf x^*$ 上（那里梯度为零），得到

$$
\Phi(\mathbf x)-\Phi(\mathbf x^*)=\frac12\mathbf e^T\mathbf A\mathbf e
=\frac12\lVert\mathbf e\rVert_A^2 .
$$

所以 $\Phi$ 的等高线是 $\lVert\mathbf x-\mathbf x^*\rVert_A=\text{常数}$ 的椭圆（高维是椭球），长短轴之比是 $\sqrt\kappa$。条件数越大，碗越像一条狭长山谷。CG 实际减小的量正是 $\lVert\mathbf e_k\rVert_A$，它单调下降；而残差范数 $\lVert\mathbf r_k\rVert$ 不必单调，这一点在第 7 节的代码图里能直接看到。

## 3 最速下降为什么慢

最自然的想法：每步沿负梯度即残差方向走，步长取该方向上的最优点。设 $\mathbf x_{k+1}=\mathbf x_k+\alpha\mathbf r_k$，代入扰动展开，$\varphi(\alpha)=\Phi(\mathbf x_k+\alpha\mathbf r_k)$ 是开口向上的抛物线：

$$
\varphi(\alpha)=\Phi(\mathbf x_k)-\alpha\lVert\mathbf r_k\rVert^2
+\frac{\alpha^2}{2}\mathbf r_k^T\mathbf A\mathbf r_k,
\qquad
\alpha_k=\frac{\lVert\mathbf r_k\rVert^2}{\mathbf r_k^T\mathbf A\mathbf r_k}.
$$

问题出在方向选择。最优步长的条件等价于新残差与刚走过的方向正交，$\mathbf r_k^T\mathbf r_{k+1}=0$；但下一步又沿 $\mathbf r_{k+1}$ 走，于是路径在狭长山谷里左右折返，形成锯齿，每步只前进一点点。根源是：相邻方向在欧氏几何里正交，但在被 $\mathbf A$ 拉伸的几何里并不正交，所以上一步消掉的误差分量会被下一步重新带回来。

**例子**：$\mathbf A=\mathrm{diag}(1,10)$，$\mathbf b=(1,10)^T$，极小点 $(1,1)$，$\kappa=10$。从 $\mathbf x_0=\mathbf 0$ 出发，$\mathbf r_0=(1,10)^T$，步长 $\alpha_0=(1+100)/(1+1000)=101/1001\approx0.1009$，走到 $\mathbf x_1\approx(0.1009,\,1.009)^T$：纵坐标已经冲过极小点，横坐标却只走了十分之一。新残差 $\mathbf r_1=(900/1001,\,-90/1001)^T$，方向几乎水平，下一步主要修正横坐标，又会把纵坐标带偏。图 1 右图画了这个锯齿；同样的起点，CG 两步到达。

## 4 $A$-共轭方向：让每一步互不干扰

### 4.1 定义与解耦

若一组方向满足

$$
\mathbf p_i^T\mathbf A\mathbf p_j=0\quad(i\ne j),
$$

称它们彼此 **$A$-共轭**。这相当于在内积 $\langle\mathbf u,\mathbf v\rangle_A=\mathbf u^T\mathbf A\mathbf v$ 下正交——正定性保证这确实是一个内积，只是几何被 $\mathbf A$ 拉伸了。等高线椭圆在这个几何里变回圆，于是「正交」重新意味着「互不干扰」。

为什么互不干扰？设已有一组共轭方向，把解写成 $\mathbf x=\mathbf x_0+\sum_i\alpha_i\mathbf p_i$，代入扰动展开：

$$
\Phi(\mathbf x)=\Phi(\mathbf x_0)-\sum_i\alpha_i\mathbf p_i^T\mathbf r_0
+\frac12\sum_{i,j}\alpha_i\alpha_j\,\mathbf p_i^T\mathbf A\mathbf p_j .
$$

共轭性使交叉项 $i\ne j$ 全部消失，剩下的每一项只含一个 $\alpha_i$，于是每个步长可以独立极小化：$\alpha_i=\mathbf p_i^T\mathbf r_0/(\mathbf p_i^T\mathbf A\mathbf p_i)$。沿一个方向走完最优点后，后面的方向不会破坏它。$n$ 个共轭方向走一遍，精确到达极小点，且每个方向只用一次——这正是 CG 与最速下降的本质区别。

### 4.2 方向从哪里来

构造共轭方向的笨办法是对任意一组基做 $A$-内积下的 Gram–Schmidt 正交化，但要存 $n$ 个长 $n$ 的向量，$O(n^2)$ 存储，对大问题不可行。CG 的巧妙之处是**边走边构造**：新方向只用当前残差和上一个方向拼出来，

$$
\mathbf p_{k+1}=\mathbf r_{k+1}+\beta_k\mathbf p_k,
$$

而第 5 节的归纳证明会说明：这样拼出的方向自动与**所有**旧方向共轭，不只是上一个。只需存几个向量，存储 $O(n)$。

## 5 CG 的完整推导

### 5.1 步长 $\alpha_k$

第 $k$ 步沿 $\mathbf p_k$ 前进：$\mathbf x_{k+1}=\mathbf x_k+\alpha\mathbf p_k$，残差随之更新 $\mathbf r_{k+1}=\mathbf r_k-\alpha\mathbf A\mathbf p_k$（由 $\mathbf r=\mathbf b-\mathbf A\mathbf x$ 直接得到，不必重算 $\mathbf b-\mathbf A\mathbf x_{k+1}$）。一维函数

$$
\varphi(\alpha)=\Phi(\mathbf x_k)-\alpha\,\mathbf p_k^T\mathbf r_k
+\frac{\alpha^2}{2}\mathbf p_k^T\mathbf A\mathbf p_k
$$

求导置零，得 $\alpha_k=\mathbf p_k^T\mathbf r_k/(\mathbf p_k^T\mathbf A\mathbf p_k)$，分母由正定性为正。等价条件是 $\mathbf p_k^T\mathbf r_{k+1}=0$：新残差与刚走过的方向正交。

### 5.2 系数 $\beta_k$ 与归纳证明

取 $\mathbf p_0=\mathbf r_0$。我们用归纳法维持三个不变量（第 $k$ 步开始时成立）：

1. $\mathbf r_k$ 与 $\mathbf p_0,\dots,\mathbf p_{k-1}$ 全部正交；
2. $\mathbf p_k$ 与 $\mathbf p_0,\dots,\mathbf p_{k-1}$ 全部 $A$-共轭；
3. $\mathbf p_k^T\mathbf r_k=\lVert\mathbf r_k\rVert^2$（由 $\mathbf p_k=\mathbf r_k+\beta_{k-1}\mathbf p_{k-1}$ 和不变量 1 得到）。

由不变量 3，步长简化为 $\alpha_k=\lVert\mathbf r_k\rVert^2/(\mathbf p_k^T\mathbf A\mathbf p_k)$。走完这一步后，对 $i<k$：

$$
\mathbf p_i^T\mathbf r_{k+1}
=\mathbf p_i^T\mathbf r_k-\alpha_k\mathbf p_i^T\mathbf A\mathbf p_k=0-0=0,
$$

两项分别由不变量 1、2 为零；$i=k$ 时由一维极小条件也为零。所以 $\mathbf r_{k+1}$ 与所有旧方向正交。又因为 $\mathbf p_i=\mathbf r_i+\beta_{i-1}\mathbf p_{i-1}$ 是三角关系，$\mathrm{span}\{\mathbf p_0,\dots,\mathbf p_k\}=\mathrm{span}\{\mathbf r_0,\dots,\mathbf r_k\}$，于是 $\mathbf r_{k+1}$ 也与所有旧残差正交：**残差两两正交**。

现在选 $\beta_k$ 使新方向 $\mathbf p_{k+1}=\mathbf r_{k+1}+\beta_k\mathbf p_k$ 与 $\mathbf p_k$ 共轭：

$$
0=\mathbf p_{k+1}^T\mathbf A\mathbf p_k
=\mathbf r_{k+1}^T\mathbf A\mathbf p_k+\beta_k\mathbf p_k^T\mathbf A\mathbf p_k
\;\Longrightarrow\;
\beta_k=-\frac{\mathbf r_{k+1}^T\mathbf A\mathbf p_k}{\mathbf p_k^T\mathbf A\mathbf p_k}.
$$

化简分子：由残差更新式 $\mathbf A\mathbf p_k=(\mathbf r_k-\mathbf r_{k+1})/\alpha_k$，且 $\mathbf r_{k+1}^T\mathbf r_k=0$，得 $\mathbf r_{k+1}^T\mathbf A\mathbf p_k=-\lVert\mathbf r_{k+1}\rVert^2/\alpha_k$。再代入 $\alpha_k$ 的表达式，得到 Fletcher–Reeves 公式

$$
\beta_k=\frac{\lVert\mathbf r_{k+1}\rVert^2}{\lVert\mathbf r_k\rVert^2}\ge0.
$$

最后是全章最关键的一步：$\mathbf p_{k+1}$ 自动与更早的 $\mathbf p_i$（$i<k$）共轭，因为

$$
\mathbf p_{k+1}^T\mathbf A\mathbf p_i
=\underbrace{\mathbf r_{k+1}^T\mathbf A\mathbf p_i}_{=\,\mathbf r_{k+1}^T(\mathbf r_i-\mathbf r_{i+1})/\alpha_i\,=\,0}
+\beta_k\underbrace{\mathbf p_k^T\mathbf A\mathbf p_i}_{=\,0}=0.
$$

第一项为零是因为 $\mathbf r_{k+1}$ 与旧残差 $\mathbf r_i,\mathbf r_{i+1}$ 都正交。这就是**短递推**成立的原因：只需记住上一个方向，历史全部被正交性「压缩」掉了。不变量由此传到第 $k+1$ 步，归纳完成。

### 5.3 算法

$$
\begin{aligned}
&\mathbf r_0=\mathbf b-\mathbf A\mathbf x_0,\quad \mathbf p_0=\mathbf r_0,\\
&\alpha_k=\frac{\lVert\mathbf r_k\rVert^2}{\mathbf p_k^T\mathbf A\mathbf p_k},\qquad
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf p_k,\qquad
\mathbf r_{k+1}=\mathbf r_k-\alpha_k\mathbf A\mathbf p_k,\\
&\beta_k=\frac{\lVert\mathbf r_{k+1}\rVert^2}{\lVert\mathbf r_k\rVert^2},\qquad
\mathbf p_{k+1}=\mathbf r_{k+1}+\beta_k\mathbf p_k .
\end{aligned}
$$

每步的计算量：一次矩阵乘向量 $\mathbf A\mathbf p_k$（主要成本），两次内积，几次向量加法。停机准则通常用相对残差 $\lVert\mathbf r_k\rVert/\lVert\mathbf b\rVert$ 小于容差。注意 $\mathbf A\mathbf p_k$ 只算一次、两处使用（步长分母与残差更新），这是实现时最容易浪费的地方。

两个直接推论：

- **有限终止**：非零残差两两正交，$\mathbb R^n$ 中至多有 $n$ 个，所以精确算术下至多 $n$ 步到达精确解。CG 既是直接法也是迭代法；实际中因浮点舍入，正交性逐渐丢失，把它当迭代法用，容差到了就停。
- **最优性**：$\mathbf x_k$ 在仿射子空间 $\mathbf x_0+\mathcal K_k$ 上使 $\Phi$ 最小（第 7 节），等价于 $\lVert\mathbf e_k\rVert_A$ 在该子空间上最小。CG 每步都在「目前能到达的范围」内做到最好。

## 6 手算例子与代码实操

### 6.1 手算：两步到达精确解

回到 $\mathbf A=[[4,1],[1,3]]$，$\mathbf b=(1,2)^T$，取 $\mathbf x_0=\mathbf 0$。

第 0 步：$\mathbf r_0=\mathbf p_0=(1,2)^T$，$\mathbf A\mathbf p_0=(6,7)^T$，

$$
\alpha_0=\frac{1^2+2^2}{1\times6+2\times7}=\frac{5}{20}=\frac14,\qquad
\mathbf x_1=\left(\frac14,\frac12\right)^T,\qquad
\mathbf r_1=\mathbf r_0-\frac14(6,7)^T=\left(-\frac12,\frac14\right)^T.
$$

检查：$\mathbf r_0^T\mathbf r_1=-1/2+1/2=0$，残差正交成立。接着

$$
\beta_0=\frac{1/4+1/16}{5}=\frac{1}{16},\qquad
\mathbf p_1=\mathbf r_1+\frac{1}{16}\mathbf p_0
=\left(-\frac{7}{16},\frac38\right)^T.
$$

检查共轭性：$\mathbf A\mathbf p_1=(-11/8,\,11/16)^T$，$\mathbf p_0^T\mathbf A\mathbf p_1=-11/8+22/16=0$，成立。注意 $\mathbf p_1$ 与 $\mathbf p_0$ 在欧氏几何里并不正交（内积为 $-7/16+12/16=5/16\ne0$），共轭是 $A$-几何里的正交。

第 1 步：

$$
\alpha_1=\frac{\lVert\mathbf r_1\rVert^2}{\mathbf p_1^T\mathbf A\mathbf p_1}
=\frac{5/16}{55/64}=\frac{4}{11},\qquad
\mathbf x_2=\mathbf x_1+\frac{4}{11}\mathbf p_1
=\left(\frac{1}{11},\frac{7}{11}\right)^T=\mathbf x^*.
$$

两步（等于 $n=2$）精确到达，与有限终止一致。图 1 左图画了这条路径：第一步沿残差方向，第二步沿共轭方向直达碗底，没有折返。

### 6.2 代码实操：核心求解器

下面是配套脚本中 CG 的核心实现（完整版含预条件接口，见脚本）。注意它接收的是「$\mathbf A$ 乘向量」的函数而不是矩阵本身，这就是矩阵自由写法：

```python
def cg(matvec, b, x0=None, tol=1e-10, maxiter=None, precond=None):
    """（预条件）共轭梯度法，解 A x = b，要求 A 对称正定。
    matvec : 函数，输入 v 返回 A @ v（不必组装矩阵 A）
    precond: 可选函数，输入 r 返回 M^{-1} r；不给是普通 CG，给了是 PCG
    """
    b = np.asarray(b, dtype=float)
    n = b.size
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    if maxiter is None:
        maxiter = 10 * n
    r = b - matvec(x)                       # 残差 = 负梯度
    z = r.copy() if precond is None else precond(r)   # PCG 中 z = M^{-1} r
    p = z.copy()                            # 第一个搜索方向
    rz = float(r @ z)                       # 普通 CG 时就是 ||r||^2
    bnorm = np.linalg.norm(b) or 1.0
    rel_hist = [np.linalg.norm(r) / bnorm]
    for _ in range(maxiter):
        Ap = matvec(p)                      # 每步唯一一次矩阵-向量乘积
        alpha = rz / float(p @ Ap)          # 沿 p 的精确一维极小步长
        x = x + alpha * p                   # 更新解
        r = r - alpha * Ap                  # 更新残差（不必重算 b - A x）
        rel_hist.append(np.linalg.norm(r) / bnorm)
        if rel_hist[-1] < tol:
            break
        z = r.copy() if precond is None else precond(r)
        rz_new = float(r @ z)
        beta = rz_new / rz                  # 使新方向与旧方向 A-共轭
        p = z + beta * p                    # 新方向 = 新残差 + 旧方向修正
        rz = rz_new
    return x, rel_hist
```

运行演示 1，输出与手算逐项一致，正交与共轭的数值验证为零：

```text
演示 1：2x2 手算例子  A=[[4,1],[1,3]], b=[1,2], x0=[0,0]
特征值: [2.38196601 4.61803399]  条件数: 1.938748901931751
精确解 x* = [0.09090909 0.63636364] （即 [1/11, 7/11]）
第 0 步: alpha=0.250000  x_1=[0.25 0.5 ]  r_1=[-0.5   0.25]
         beta=0.062500  p_1=[-0.4375  0.375 ]
第 1 步: alpha=0.363636  x_2=[0.090909 0.636364]  r_2=[0. 0.]
验证残差正交:      r0·r1   = 0.000e+00（应为 0）
验证方向 A-共轭:   p0^T A p1 = 0.000e+00（应为 0）
最终相对残差 = 0.000e+00，共 2 步（n=2）
```

![图 1：左为手算例子的 CG 路径，两步到达极小点；右为病态问题上最速下降的锯齿与 CG 的两步到达](../assets/cg-contours-paths.svg)

图 1：等高线与迭代路径。左图条件数约 1.94，等高线接近圆形；右图条件数 10，等高线拉成长椭圆，最速下降左右折返，CG 仍两步到达——二维时 CG 的步数上限就是 2，与条件数无关。

## 7 收敛速度：Krylov 子空间与特征值分布

### 7.1 CG 在 Krylov 子空间上取最优

由递推关系归纳可得 $\mathbf r_k,\mathbf p_k\in\mathcal K_{k+1}=\mathrm{span}\{\mathbf r_0,\mathbf A\mathbf r_0,\dots,\mathbf A^k\mathbf r_0\}$，且 $\mathbf x_k\in\mathbf x_0+\mathcal K_k$。又因为 $\mathbf r_k$ 与 $\mathcal K_k$ 中所有向量正交（残差两两正交加三角关系），梯度 $-\mathbf r_k$ 与可行方向全体正交，这正是 $\mathbf x_k$ 在 $\mathbf x_0+\mathcal K_k$ 上极小化 $\Phi$ 的充要条件。所以 CG 的每一步都是「在目前展开的子空间内最优」，子空间每步多一个维度 $\mathbf A^k\mathbf r_0$。

误差的表达式更能说明问题：$\mathbf e_k=\mathbf x^*-\mathbf x_k$ 可以写成 $\mathbf e_k=q_k(\mathbf A)\mathbf e_0$，其中 $q_k$ 是 $k$ 次多项式且 $q_k(0)=1$（因为 $\mathbf x_k-\mathbf x_0$ 是 $\mathbf A$ 的 $k-1$ 次多项式作用在 $\mathbf r_0=\mathbf A\mathbf e_0$ 上）。CG 在所有这样的多项式中选使 $\lVert q_k(\mathbf A)\mathbf e_0\rVert_A$ 最小的那个。把 $\mathbf e_0$ 按特征向量展开，问题变成：在特征值集合 $\{\lambda_i\}$ 上找一个 $q_k(0)=1$ 的多项式，尽量把所有 $q_k(\lambda_i)$ 压小。

由此立刻得到三条结论：

- **不同特征值的个数决定上限**：若 $\mathbf A$ 只有 $m$ 个不同特征值，取 $q_m(\lambda)=\prod_{i}(1-\lambda/\lambda_i)$ 就在每个特征值处为零，CG 至多 $m$ 步终止，与 $n$ 无关。
- **特征值成簇则快**：多项式只需在每个簇附近压小，簇数少时低次多项式就够。
- **条件数界是最坏情形**：用 Chebyshev 多项式在区间 $[\lambda_{\min},\lambda_{\max}]$ 上估计，得到经典界

$$
\lVert\mathbf e_k\rVert_A\le
2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^k\lVert\mathbf e_0\rVert_A .
$$

注意是 $\sqrt\kappa$ 而不是最速下降的 $\kappa$ 量级，这是 CG 的第一个加速来源；但这个界只用区间端点，忽略了特征值的内部结构，通常悲观得多。

### 7.2 代码实操：Poisson 方程与谱成簇

一维 Poisson 方程的系数矩阵是对角 2、次对角 $-1$ 的三对角矩阵（离散 $-u''=f$），是椭圆型偏微分方程离散的原型，特征值从约 $(\pi/(n+1))^2$ 铺到 4，条件数随 $n^2$ 增长。演示 3 取 $n=100$、随机右端：

```text
演示 3：一维 Poisson 方程 n=100，最速下降 vs CG（图 2）
条件数 kappa(A) = 4.134e+03
最速下降: 3000 步后相对残差仍有 0.045（未达标）
CG      : 100 步（=n，有限终止）相对残差 1.831e-15
```

![图 2：一维 Poisson 方程 n=100 的残差与 A-范数误差历史](../assets/cg-residual-poisson.svg)

图 2：最速下降 3000 步相对残差仍有 0.045；CG 的残差范数并不单调（先降后升），但 $A$-范数误差单调下降，最后在第 100 步有限终止。这提醒我们：残差曲线抖动不等于算法出问题，CG 保证的是能量误差单调。

演示 4 直接验证「成簇则快」：两个 $90\times90$ 矩阵条件数相近，一个特征值挤在 1、10、100 三个簇附近，另一个在 $[1,100]$ 上对数均匀铺开：

```text
演示 4：特征值成簇 vs 分散（图 3）
成簇谱: 条件数=122.7，CG 41 步达到相对残差 1e-10
分散谱: 条件数=100.0，CG 87 步达到相对残差 1e-10
```

![图 3：条件数相近时，特征值成簇的系统 CG 收敛明显更快](../assets/cg-spectrum-clustering.svg)

图 3：条件数甚至略大的成簇谱反而快一倍多。**CG 真正怕的不是条件数大，而是特征值分散**——这正是预条件改进的着力点：把谱「捏」成簇。

## 8 改进剖析：CG 的四条改进路线

原始 CG 的局限很清楚：要求对称正定、谱分散时慢、只适用于二次函数、有限精度下正交性会丢。改进方法基本沿四条路线展开：换几何（预条件）、推广函数（非线性 CG）、推广矩阵类（变体算法）、稳住数值（停机与重正交）。逐条剖析。

### 8.1 预条件：先把谱捏成簇（PCG）

想法：找一个对称正定矩阵 $\mathbf M\approx\mathbf A$，且 $\mathbf M^{-1}\mathbf r$ 容易算，改解等价系统 $\mathbf M^{-1}\mathbf A\mathbf x=\mathbf M^{-1}\mathbf b$。麻烦在于 $\mathbf M^{-1}\mathbf A$ 一般不对称，不能直接套 CG。解法是做对称化变换：写 $\mathbf M=\mathbf L\mathbf L^T$（Cholesky 分解），定义

$$
\hat{\mathbf A}=\mathbf L^{-1}\mathbf A\mathbf L^{-T},\qquad
\hat{\mathbf x}=\mathbf L^T\mathbf x,\qquad
\hat{\mathbf b}=\mathbf L^{-1}\mathbf b,
$$

则 $\hat{\mathbf A}$ 对称正定，对它跑 CG，再把变量换回来。逐步代换可得等价的 PCG 递推：记 $\mathbf z_k=\mathbf M^{-1}\mathbf r_k$，则

$$
\alpha_k=\frac{\mathbf r_k^T\mathbf z_k}{\mathbf p_k^T\mathbf A\mathbf p_k},\qquad
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf p_k,\qquad
\mathbf r_{k+1}=\mathbf r_k-\alpha_k\mathbf A\mathbf p_k,
$$

$$
\beta_k=\frac{\mathbf r_{k+1}^T\mathbf z_{k+1}}{\mathbf r_k^T\mathbf z_k},\qquad
\mathbf p_{k+1}=\mathbf z_{k+1}+\beta_k\mathbf p_k .
$$

与普通 CG 的差别只在内积 $\lVert\mathbf r\rVert^2$ 换成 $\mathbf r^T\mathbf M^{-1}\mathbf r$、方向更新里 $\mathbf r_{k+1}$ 换成 $\mathbf z_{k+1}$——第 6.2 节代码里 `precond` 参数做的就是这件事。$\mathbf M=\mathbf A$ 时一步收敛，但那等于直接求解；预条件的艺术是在「$\mathbf M$ 接近 $\mathbf A$」与「$\mathbf M^{-1}\mathbf r$ 便宜」之间折中。收敛速度由 $\mathbf M^{-1}\mathbf A$ 的特征值分布决定（它与 $\hat{\mathbf A}$ 相似，特征值相同且为正）。

常见预条件子，按构造难度排列：

| 预条件子 | $\mathbf M$ 的取法 | 适用场景 |
|---|---|---|
| Jacobi | $\mathbf M=\mathrm{diag}(\mathbf A)$ | 变量尺度差异大时先拉齐尺度 |
| SSOR | 对称逐次超松弛扫一遍 | 稀疏矩阵，串行实现简单 |
| 不完全 Cholesky IC(0) | Cholesky 分解但丢弃填充元 | 二维/三维椭圆问题的主力 |
| 多重网格 | 粗细网格层级修正 | Poisson 类问题，近乎与 $n$ 无关的步数 |
| 区域分解 | 子区域局部求解拼接 | 并行大规模问题 |
| 物理近似 | 用常系数/一维近似代替真实算子 | 反演问题里常用参考模型近似 |

**代码实操**：演示 5 构造一个病态纯粹来自变量尺度的系统 $\mathbf A=\mathbf S\mathbf T\mathbf S$，其中 $\mathbf T$ 是 Poisson 矩阵加单位阵（本身温和），$\mathbf S=\mathrm{diag}(s_i)$，$s_i$ 从 $10^{-2}$ 铺到 $10^{2}$。Jacobi 预条件 $\mathbf M=\mathrm{diag}(\mathbf A)$ 恰好把尺度抵消，等价于在 $\mathbf T$ 上跑 CG：

```text
演示 5：Jacobi 预条件共轭梯度 PCG（图 4）
条件数 kappa(A) = 2.455e+08（病态纯粹来自变量尺度）
普通 CG      : 3000 步后相对残差仍有 0.022（未达标）
Jacobi-PCG   : 26 步达到相对残差 1e-10
```

![图 4：尺度病态系统上 Jacobi 预条件前后的残差历史](../assets/cg-preconditioning.svg)

图 4：普通 CG 被尺度拖住，3000 步未达标；Jacobi-PCG 26 步完成。真实问题里尺度只是病态来源之一，IC(0)、多重网格处理的是更深层的谱结构，但原理相同：**预条件不改变解，只改变几何，让 CG 看到的谱更成簇**。

两个使用约束：$\mathbf M$ 必须对称正定且**每步固定不变**。若 $\mathbf M^{-1}\mathbf r$ 本身用内迭代近似、每步精度不同，递推的共轭性会被破坏，需要柔性 CG（flexible CG）多存一个方向来修正。

### 8.2 非线性推广：目标函数不是二次的

反演问题里目标函数 $\Phi(\mathbf m)$ 一般非线性，没有现成的 $\mathbf A,\mathbf b$。非线性 CG 把递推改写成只用梯度的形式：

$$
\mathbf p_k=-\mathbf g_k+\beta_{k-1}\mathbf p_{k-1},\qquad
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf p_k,
$$

其中 $\mathbf g_k=\nabla\Phi(\mathbf x_k)$，步长 $\alpha_k$ 不再有闭式公式，改用线搜索（满足 Wolfe 条件的步长：函数充分下降且斜率充分变平）。线性情形中等价的 $\beta$ 公式到非线性时分家，常见三种：

$$
\beta^{\mathrm{FR}}=\frac{\lVert\mathbf g_{k+1}\rVert^2}{\lVert\mathbf g_k\rVert^2},\qquad
\beta^{\mathrm{PR}}=\frac{\mathbf g_{k+1}^T(\mathbf g_{k+1}-\mathbf g_k)}{\lVert\mathbf g_k\rVert^2},\qquad
\beta^{\mathrm{PR+}}=\max(0,\beta^{\mathrm{PR}}).
$$

PR+ 的截断让它在方向变差时自动重启为负梯度方向，实际中通常优于 FR，但前提是线搜索足够精确（强 Wolfe 条件）。另外每 $n$ 步或当 $\lvert\mathbf g_{k+1}^T\mathbf g_k\rvert\ge0.2\lVert\mathbf g_{k+1}\rVert^2$（相邻梯度失去近正交性）时重启，也是标准做法。

**代码实操**：演示 6b 用 Rosenbrock 函数 $f(x,y)=(1-x)^2+100(y-x^2)^2$（香蕉形狭长山谷，极小点 $(1,1)$）对比两种 $\beta$，线搜索只用简单的 Armijo 回溯：

```text
演示 6b：非线性 CG 求 Rosenbrock 函数极小值（极小点 (1,1)）
非线性 CG(FR) 190 步到达 x=[1.000001 1.000001]，f=5.402e-13，||g||=6.635e-07
非线性 CG(PR+) 1124 步到达 x=[1. 1.]，f=4.613e-14，||g||=9.612e-07
```

这个结果看似与「PR+ 更好」的经验相反，原因正是线搜索太粗：Armijo 只保证下降、不保证斜率变平，PR 公式的推导前提（近似精确线搜索下 $\mathbf g_{k+1}^T\mathbf p_k\approx0$）不成立。教训是：**非线性 CG 的表现是 $\beta$ 公式与线搜索质量的联合结果**，不能只换公式不换线搜索。大地电磁反演软件 ModEM 用的正是非线性共轭梯度（NLCG）配线搜索，直接在非线性目标函数上迭代，避免组装 Hessian。

### 8.3 矩阵类推广：不对称、不定、最小二乘

CG 的短递推依赖对称性。矩阵类一变，算法随之分化：

| 问题类型 | 代表算法 | 与 CG 的关系 |
|---|---|---|
| 对称正定 | CG / PCG | 本章主角，短递推 |
| 对称不定 | MINRES | 同样用 Lanczos 三项递推，极小化残差范数 |
| 不对称 | GMRES | Arnoldi 正交化，基向量越存越多，需重启 |
| 不对称 | BiCGSTAB | 双共轭梯度的稳定化版，短递推但残差曲线抖动 |
| 最小二乘 $\min\lVert\mathbf A\mathbf x-\mathbf b\rVert$ | LSQR / CGLS | 隐式处理正规方程，避免条件数平方 |
| 非线性优化 | 非线性 CG（FR/PR+） | 只用梯度与线搜索 |

选择原则：能保持对称正定就不要放弃它——短递推意味着低存储、低通信。反演里把 Gauss–Newton 步写成正规方程形式、保证系数矩阵对称正定，正是为了能用 CG/PCG。

### 8.4 复数与 Hermitian 情形

$\mathbf A$ 为 Hermitian 正定（$\mathbf A^a=\mathbf A$）时，推导逐字成立，只需把转置换成共轭转置，内积用书中约定 $\langle\mathbf f,\mathbf g\rangle=\sum_i f_ig_i^*$：

$$
\alpha_k=\frac{\langle\mathbf r_k,\mathbf r_k\rangle}{\langle\mathbf A\mathbf p_k,\mathbf p_k\rangle},\qquad
\beta_k=\frac{\langle\mathbf r_{k+1},\mathbf r_{k+1}\rangle}{\langle\mathbf r_k,\mathbf r_k\rangle},
$$

$\alpha_k,\beta_k$ 仍为正实数。大地电磁里数据是复数（阻抗）、模型参数是实数（电阻率），Gauss–Newton Hessian 取 $\operatorname{Re}(\mathbf J^H\mathbf W\mathbf J)$ 加正则化项后是实对称正定的，仍在 CG 的适用范围内；正演算子本身的复对称系统则通常交给直接法或 BiCGSTAB 类方法。

### 8.5 数值稳定性、停机与矩阵自由

**正交性丢失**：有限精度下残差正交性逐渐被舍入误差侵蚀，CG 的实际收敛比精确算术慢，有时残差曲线出现平台期。对策包括重正交化（存全部方向，成本回到 $O(nk)$，只在中小问题可行）和重启。对大问题通常容忍它：把 CG 当迭代法，容差设在数据噪声水平之上即可。

**停机准则**：相对残差是最常用的，但要注意预条件情形下 $\sqrt{\mathbf r_k^T\mathbf z_k}$ 与真实残差范数不是一回事，报告时应换算回 $\lVert\mathbf r_k\rVert$。还有一个漂亮的能量误差估计：每步泛函下降量是 $\frac12\alpha_k\lVert\mathbf r_k\rVert^2$，累加可得 $\lVert\mathbf e_k\rVert_A^2=\sum_{j\ge k}\alpha_j\lVert\mathbf r_j\rVert^2$，用已算出的量就能估计剩余误差。

**矩阵自由与并行**：CG 只需要 $\mathbf A$ 乘向量的规则。演示 6a 对 Poisson 算子只写乘法规则、不组装矩阵，结果与直接求解一致：

```text
演示 6a：矩阵自由 CG——只给乘法规则，不组装矩阵
矩阵自由 CG 50 步，与直接求解的差 ||x_cg - x_direct|| = 5.924e-13
```

并行实现时，每步两次内积是全局归约（所有进程通信），是扩展性瓶颈；流水线 CG 把归约与矩阵乘重叠，$s$-步 CG 一次算多个 Krylov 向量摊薄通信。对反演问题，矩阵自由更是刚需：Hessian 乘向量通过一次伪正演加一次伴随求解完成（第 9 节），显式 Hessian 根本存不下。

## 9 落到大地电磁反演

大地电磁 Gauss–Newton 反演每步解

$$
\left(\mathbf J^T\mathbf C_d^{-1}\mathbf J+\lambda\mathbf L^T\mathbf L\right)\Delta\mathbf m
=-\nabla\Phi(\mathbf m),
$$

其中 $\mathbf J$ 是灵敏度矩阵，$\mathbf C_d$ 是数据协方差，$\lambda\mathbf L^T\mathbf L$ 是光滑正则化。系数矩阵对称半正定；正则化项（或先验协方差逆 $\mathbf C_m^{-1}$）补上正定性，于是 CG/PCG 直接适用。要点：

- **只算乘积不组装**：Hessian 乘向量 $\mathbf v\mapsto\mathbf J^T(\mathbf C_d^{-1}(\mathbf J\mathbf v))+\lambda\mathbf L^T\mathbf L\mathbf v$ 中，$\mathbf J\mathbf v$ 是一次伪正演，$\mathbf J^T\mathbf w$ 是一次伴随求解。CG 每步的成本约等于两次正演量级。
- **预条件决定成败**：数据项 $\mathbf J^T\mathbf C_d^{-1}\mathbf J$ 的谱通常高度分散（深部参数灵敏度低），裸 CG 步数随网格加密而涨。常用对角近似（Hessian 对角元估计）、光滑算子逆 $(\lambda\mathbf L^T\mathbf L+\mu\mathbf I)^{-1}$ 的近似，或参考模型的一维近似作预条件。
- **非线性路线**：ModEM 的 NLCG 直接对非线性目标函数做非线性 CG（第 8.2 节），用线搜索代替 Gauss–Newton 的线性化，梯度由伴随法给出。两条路线共享同一套共轭方向思想。
- **容差与正则化的关系**：CG 提前停机本身有正则化效果（先拟合大特征值方向、后拟合小特征值方向），但它与显式正则化参数 $\lambda$ 的作用不可互相替代，论文里应分别报告迭代步数、停机容差与 $\lambda$，否则结果不可复现。
- **不精确 Newton**：外层 Gauss–Newton 不必把线性系统解到机器精度，内层 CG 容差随外层梯度减小而收紧（强迫项策略），总正演次数通常大幅减少。

## 10 常见误解与自检题

先说三个常见误解：

- 「CG 是梯度下降的加速版」——不准确。CG 的方向是共轭方向组，梯度（残差）只是构造原料；它的最优性来自 Krylov 子空间上的极小化。
- 「条件数大 CG 就慢」——不完整。谱成簇时条件数再大也快（图 3、图 4），决定速度的是特征值分布。
- 「残差不单调说明实现有 bug」——不对。CG 保证 $A$-范数误差单调，残差范数可以起伏（图 2）。

自检题（答案附在每题后，建议先自己想）：

1. 为什么 $\beta_k$ 只需要上一个方向就能保证与全部旧方向共轭？
   答：$\mathbf p_{k+1}^T\mathbf A\mathbf p_i$ 中第一项化为 $\mathbf r_{k+1}$ 与旧残差的内积，由残差两两正交为零；第二项由归纳假设为零（第 5.2 节）。
2. $\mathbf A$ 的特征值只有 1 和 100 两个值（各重数 $n/2$），CG 至多几步终止？
   答：至多 2 步。不同特征值只有 2 个，二次多项式 $(1-\lambda)(1-\lambda/100)$ 在谱上处处为零。
3. 把 $\mathbf b$ 换成 $\mathbf A$ 的某个特征向量，CG 几步收敛？为什么？
   答：1 步。$\mathbf r_0$ 沿特征向量方向，$\alpha_0=1/\lambda$ 一步到位，Krylov 子空间一维就够。
4. PCG 中预条件子 $\mathbf M$ 每步用不同精度的内迭代近似，会破坏什么？
   答：破坏共轭性的归纳前提（等价变换要求 $\mathbf M$ 固定），需要柔性 CG 修正。
5. 最小二乘问题为什么不直接对 $\mathbf A^a\mathbf A$ 跑 CG？
   答：条件数被平方，$\kappa(\mathbf A^a\mathbf A)=\kappa(\mathbf A)^2$，且显式乘积会破坏稀疏性；用 LSQR/CGLS 隐式处理。

## 11 代码与图片索引

- 代码：[conjugate_gradient_examples.py](../examples/conjugate_gradient_examples.py)，运行 `python3 examples/conjugate_gradient_examples.py` 依次执行 6 个演示并生成下面 4 张图，只依赖 numpy 与 matplotlib。
- 图 1 `assets/cg-contours-paths.svg`：等高线与路径（手算例子 + 病态锯齿对比）。
- 图 2 `assets/cg-residual-poisson.svg`：Poisson 方程上最速下降与 CG 的残差/误差历史。
- 图 3 `assets/cg-spectrum-clustering.svg`：特征值成簇与分散的收敛对比。
- 图 4 `assets/cg-preconditioning.svg`：Jacobi 预条件前后的残差历史。

参考文献：Hestenes & Stiefel (1952), *Methods of conjugate gradients for solving linear systems*, J. Res. NBS 49(6)；Fletcher & Reeves (1964), *Function minimization by conjugate gradients*, Comput. J. 7(2)；Polak & Ribière (1969), *Note sur la convergence de méthodes de directions conjuguées*, Rev. Fr. Inform. Rech. Opér. 3(16)；Shewchuk (1994), *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain*；Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM；Nocedal & Wright (2006), *Numerical Optimization*, 2nd ed., Springer（非线性 CG 与线搜索）。

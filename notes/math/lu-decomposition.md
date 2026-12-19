# LU 分解：从三角方程组到 Crout 公式、选主元与 LDLᵀ

> 一句话：**LU 分解把一个难解的方程组 $\mathbf A\mathbf x=\mathbf b$，拆成两个容易解的三角方程组**。先把 $\mathbf A$ 写成下三角矩阵 $\mathbf L$ 与上三角矩阵 $\mathbf U$ 的乘积 $\mathbf A=\mathbf{LU}$，再依次解 $\mathbf L\mathbf y=\mathbf b$ 和 $\mathbf U\mathbf x=\mathbf y$。分解只做一次，之后换多少个右端项 $\mathbf b$，都只需重复便宜的三角求解。
>
> 本章按初学者路线展开：每个公式先解释符号，再写成分量（求和）形式并核对维度，最后用同一个 $3\times3$ 例子手算验证。全部代码在 [lu_examples.py](../examples/lu_examples.py)（只依赖 numpy 与 matplotlib，中文注释），运行 `python lu_examples.py` 会打印正文所有数值并重新生成本章 8 张图。

## 初学者路线与符号表

### 阅读顺序

只需要三样前置知识：**矩阵乘法**（知道 $(\mathbf{AB})_{ij}=\sum_k A_{ik}B_{kj}$，即第 $i$ 行乘第 $j$ 列再求和）、**解二元一次方程组**（知道消元法）、**下标**（知道 $a_{ij}$ 表示第 $i$ 行第 $j$ 列的元素）。

建议顺序：第 1 节先看懂「三角方程组为什么容易解」，第 2 节推导分解公式并手算主例子，第 3 节用分解解方程；第 4 节把分解与熟悉的消元法对上，第 5 节处理主元为零或太小的情况；第 6 节是对称矩阵的 $LDL^T$（包含你问过的归纳证明），第 7、8 节讲数值稳定性与稀疏矩阵，最后落到大地电磁反演。每节末尾的代码建议亲手运行，改一个数字再看输出如何变化。

全章反复做一个动作：**把矩阵公式翻译成分量求和形式**。约定：等式左边出现的指标叫**自由指标**（决定这是哪一行、哪一个分量），只在求和号里出现、被加掉的指标叫**哑指标**。例如 $y_i=\sum_j A_{ij}x_j$ 中 $i$ 是自由指标，$j$ 是哑指标。维度核对就是检查自由指标的范围与左边向量的长度是否一致。

还有一个下标约定必须先说清：**数学公式的下标从 1 开始**（第 1 行、第 1 列），**Python 的下标从 0 开始**（第 0 行、第 0 列）。数学上的第 $s$ 阶段，对应代码里的 `s-1`。这是把公式翻译成代码时最常见的错位来源，本章代码注释里会逐处标明。

### 符号表

| 符号 | 含义 | 维度/形状 |
|---|---|---|
| $\mathbf A$ | 系数矩阵，要分解的对象 | $n\times n$ |
| $\mathbf x$，$\mathbf b$ | 未知向量、右端项（已知） | $n\times1$ |
| $\mathbf L$ | 下三角矩阵（对角线以上全为零） | $n\times n$ |
| $\mathbf U$ | 上三角矩阵（对角线以下全为零） | $n\times n$ |
| $\mathbf y$ | 中间向量，$\mathbf y=\mathbf U\mathbf x$ | $n\times1$ |
| $a_{ij},l_{ij},u_{ij}$ | $\mathbf A,\mathbf L,\mathbf U$ 第 $i$ 行第 $j$ 列的元素 | 标量 |
| $s$ | 分解的阶段号，第 $s$ 阶段算 $\mathbf L$ 第 $s$ 列与 $\mathbf U$ 第 $s$ 行 | $1,\dots,n$ |
| 主元 | 第 $s$ 阶段用来作除数的对角元（Crout 约定下是 $l_{ss}$） | 标量 |
| $\mathbf P$ | 置换矩阵，记录行交换，$\mathbf{PA}$ 是换过行的 $\mathbf A$ | $n\times n$ |
| $\mathbf D$，$d_i$ | 对角矩阵及其对角元（$LDL^T$ 中出现） | $n\times n$，标量 |
| $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$ | 残差：近似解 $\hat{\mathbf x}$ 代回方程还差多少 | $n\times1$ |
| $\kappa(\mathbf A)$ | 条件数，衡量问题本身对扰动的敏感程度 | 标量，$\ge1$ |

### 两种约定：主元放在哪边

$\mathbf A=\mathbf{LU}$ 的写法并不唯一。任取一个可逆对角矩阵 $\mathbf S$，都有

$$
\mathbf A=\mathbf{LU}=(\mathbf{LS})(\mathbf S^{-1}\mathbf U),
$$

而 $\mathbf{LS}$ 仍是下三角、$\mathbf S^{-1}\mathbf U$ 仍是上三角。也就是说，可以把 $\mathbf L$ 的每一列乘一个数、同时把 $\mathbf U$ 的对应行除以同一个数，乘积不变。要让分解唯一，必须先固定一边的对角线。常见两种固定法：

| 约定 | 固定什么 | 主元在哪里 | 谁在用 |
|---|---|---|---|
| Crout | $u_{ii}=1$（$\mathbf U$ 单位上三角） | $\mathbf L$ 的对角线 $l_{ii}$ | 你书上的约定，本章第 2、3 节 |
| Doolittle | $l_{ii}=1$（$\mathbf L$ 单位下三角） | $\mathbf U$ 的对角线 $u_{ii}$ | 多数软件与选主元算法，本章第 4、5 节 |

两种约定只是把主元在两边之间搬家，第 4 节会给出换算公式。先记住一句话：**看任何 LU 公式之前，先确认它用的是哪种约定**，否则公式里的除法位置会对不上。

## 1 三角方程组为什么容易解

### 1.1 下三角方程组：前代

设 $\mathbf L$ 是下三角矩阵，解 $\mathbf L\mathbf y=\mathbf b$。写成分量形式，第 $i$ 个方程是

$$
\sum_{k=1}^{i}l_{ik}y_k=b_i,
$$

求和只到 $k=i$，因为 $k>i$ 时 $l_{ik}=0$（对角线以上为零）。把最后一项 $l_{ii}y_i$ 单独拿出来：

$$
l_{ii}y_i+\sum_{k=1}^{i-1}l_{ik}y_k=b_i
\qquad\Longrightarrow\qquad
\boxed{\;y_i=\frac{\,b_i-\sum_{k=1}^{i-1}l_{ik}y_k\,}{l_{ii}}\;}
$$

自由指标是 $i$，哑指标是 $k$。这个公式的妙处在于：算 $y_i$ 只需要 $y_1,\dots,y_{i-1}$，而它们在前面的步骤里已经算好了。所以从 $i=1$ 开始自上而下逐个算，每个方程只剩一个未知数——这叫**前代**（forward substitution）。

手算例子。设

$$
\mathbf L=\begin{bmatrix}2&0&0\\4&-8&0\\-2&8&1\end{bmatrix},
\qquad
\mathbf b=\begin{bmatrix}3\\10\\-5\end{bmatrix}.
$$

- $i=1$：求和为空，$y_1=b_1/l_{11}=3/2=1.5$。
- $i=2$：$y_2=(b_2-l_{21}y_1)/l_{22}=(10-4\times1.5)/(-8)=4/(-8)=-0.5$。
- $i=3$：$y_3=(b_3-l_{31}y_1-l_{32}y_2)/l_{33}=(-5-(-2\times1.5)-8\times(-0.5))/1=-5+3+4=2$。

得到 $\mathbf y=(1.5,\,-0.5,\,2)^T$。注意每一步都只做「已知量的乘加，再除以对角元」。

### 1.2 上三角方程组：回代

设 $\mathbf U$ 是上三角矩阵，解 $\mathbf U\mathbf x=\mathbf y$。第 $i$ 个方程是

$$
\sum_{k=i}^{n}u_{ik}x_k=y_i,
$$

求和从 $k=i$ 开始，因为 $k<i$ 时 $u_{ik}=0$。同样把第一项单独拿出来：

$$
\boxed{\;x_i=\frac{\,y_i-\sum_{k=i+1}^{n}u_{ik}x_k\,}{u_{ii}}\;}
$$

这次算 $x_i$ 需要 $x_{i+1},\dots,x_n$，所以从 $i=n$ 开始自下而上逐个算——这叫**回代**（back substitution）。

接着上面的例子。设

$$
\mathbf U=\begin{bmatrix}1&1/2&1/2\\0&1&1/4\\0&0&1\end{bmatrix},
\qquad
\mathbf y=\begin{bmatrix}1.5\\-0.5\\2\end{bmatrix}.
$$

这里 $\mathbf U$ 的对角元全是 1（Crout 约定），公式里的除法可以省掉：

- $i=3$：$x_3=y_3=2$。
- $i=2$：$x_2=y_2-u_{23}x_3=-0.5-(1/4)\times2=-1$。
- $i=1$：$x_1=y_1-u_{12}x_2-u_{13}x_3=1.5-(1/2)(-1)-(1/2)(2)=1.5+0.5-1=1$。

得到 $\mathbf x=(1,\,-1,\,2)^T$。记住这组 $\mathbf L,\mathbf U,\mathbf b,\mathbf y,\mathbf x$，它们是全章的主例子：第 2 节会算出这个 $\mathbf L$ 和 $\mathbf U$ 是从哪个 $\mathbf A$ 分解来的，第 3 节会把两步拼成完整的求解。

### 1.3 代码实操：前代与回代

脚本里的两个函数就是上面两个公式的逐字翻译。注意 Python 下标从 0 开始：数学的 $y_i$（$i$ 从 1 起）对应代码的 `y[i]`（`i` 从 0 起）。

```python
def forward_substitution(L, b, unit_diagonal=False):
    # 前代：解 L y = b，自上而下
    n = len(b)
    y = np.zeros(n)
    for i in range(n):                       # i = 0,1,...,n-1
        already = sum(L[i, k] * y[k] for k in range(i))  # sum_{k<i} l_ik y_k
        diag = 1.0 if unit_diagonal else L[i, i]
        y[i] = (b[i] - already) / diag
    return y

def back_substitution(U, y, unit_diagonal=False):
    # 回代：解 U x = y，自下而上
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):           # i = n-1,...,1,0
        already = sum(U[i, k] * x[k] for k in range(i + 1, n))
        diag = 1.0 if unit_diagonal else U[i, i]
        x[i] = (y[i] - already) / diag
    return x
```

看输出理解什么：例子 (b) 打印的 `y = [1.5 -0.5 2.]` 与 `x = [1. -1. 2.]` 应与上面手算逐项一致。`unit_diagonal` 参数对应两种约定：哪边的对角线是 1，哪边的求解就不用除。

## 2 Crout 分解公式的推导

### 2.1 分量形式：$a_{ij}$ 是哪一段求和

现在反过来：给定 $\mathbf A$，求下三角 $\mathbf L$ 与单位上三角 $\mathbf U$（Crout 约定 $u_{ii}=1$），使 $\mathbf A=\mathbf{LU}$。按矩阵乘法定义，第 $(i,j)$ 个元素是

$$
a_{ij}=\sum_{k=1}^{n}l_{ik}u_{kj}.
$$

但求和里大多数项是零：$k>i$ 时 $l_{ik}=0$（$\mathbf L$ 对角线以上为零），$k>j$ 时 $u_{kj}=0$（$\mathbf U$ 对角线以下为零）。只有同时满足 $k\le i$ 且 $k\le j$ 的项活下来，即

$$
\boxed{\;a_{ij}=\sum_{k=1}^{\min(i,j)}l_{ik}u_{kj}\;}
$$

自由指标是 $i,j$（决定这是 $\mathbf A$ 的哪个元素），哑指标是 $k$。读法：$a_{ij}$ 等于 $\mathbf L$ 第 $i$ 行与 $\mathbf U$ 第 $j$ 列的点积，而两边非零段的重叠长度是 $\min(i,j)$。

未知数个数也对得上：$\mathbf L$ 有 $n(n+1)/2$ 个未知元（下三角含对角），$\mathbf U$ 有 $n(n-1)/2$ 个（严格上三角，对角固定为 1），合计 $n^2$ 个；方程 $\mathbf A=\mathbf{LU}$ 给出 $n^2$ 个分量方程。未知数与方程一样多，这是分解可能唯一的计数理由。

### 2.2 两种位置，两种公式

把 $a_{ij}$ 的求和按 $i$ 与 $j$ 的大小关系拆开，最后一项里恰好含一个尚未求出的未知量，解出来就是分解公式。

**情形一：$i\ge j$（对角线及其下方）。** 此时 $\min(i,j)=j$，求和的最后一项是 $k=j$ 的 $l_{ij}u_{jj}=l_{ij}$（因为 $u_{jj}=1$）：

$$
a_{ij}=\sum_{k=1}^{j-1}l_{ik}u_{kj}+l_{ij}
\qquad\Longrightarrow\qquad
\boxed{\;l_{ij}=a_{ij}-\sum_{k=1}^{j-1}l_{ik}u_{kj}\quad(i\ge j)\;}
$$

**情形二：$i<j$（对角线以上）。** 此时 $\min(i,j)=i$，最后一项是 $k=i$ 的 $l_{ii}u_{ij}$：

$$
a_{ij}=\sum_{k=1}^{i-1}l_{ik}u_{kj}+l_{ii}u_{ij}
\qquad\Longrightarrow\qquad
\boxed{\;u_{ij}=\frac{1}{l_{ii}}\left(a_{ij}-\sum_{k=1}^{i-1}l_{ik}u_{kj}\right)\quad(i<j)\;}
$$

注意两个公式的求和上限不同：算 $l_{ij}$ 时求和到 $j-1$，算 $u_{ij}$ 时求和到 $i-1$。原因就是上面 $\min(i,j)$ 的截断位置不同。求和里的每一项 $l_{ik}u_{kj}$ 都来自更靠前的列与行——这正是下一步计算顺序能成立的关键。

### 2.3 计算顺序：逐阶段推进

把两个公式按阶段 $s=1,2,\dots,n$ 组织起来：

- **第 $s$ 阶段第一步**：用情形一公式算 $\mathbf L$ 的第 $s$ 列，即 $l_{ss},l_{s+1,s},\dots,l_{ns}$。公式中求和到 $k=s-1$，用到的 $l_{ik}$ 在前 $s-1$ 列、$u_{ks}$ 在前 $s-1$ 行，都已算好。
- **第 $s$ 阶段第二步**：用情形二公式算 $\mathbf U$ 的第 $s$ 行，即 $u_{s,s+1},\dots,u_{sn}$。公式中要除以刚算好的主元 $l_{ss}$，求和同样只涉及前 $s-1$ 列与行。

所以依赖关系是单向的：第 $s$ 阶段只依赖前 $s-1$ 阶段，永远不需要「未来的」元素。这与第 6 节归纳证明里「更靠前的行已经成立」是同一种结构。唯一的要求是每个主元 $l_{ss}\ne0$，否则第二步的除法无法进行——第 5 节专门处理这种情况。

![LU 分解每个元素的计算顺序](../assets/lu-computation-order.svg)

上图是 $n=4$ 时的计算顺序：数字是先后次序，颜色是阶段号。可以看到 $\mathbf L$ 按列、$\mathbf U$ 按行交替推进，像拉链一样从左上角拉到右下角。

### 2.4 手算主例子

取全章主例子

$$
\mathbf A=\begin{bmatrix}2&1&1\\4&-6&0\\-2&7&2\end{bmatrix}.
$$

**第 1 阶段**（$s=1$，求和为空）：

$$
l_{11}=a_{11}=2,\quad l_{21}=a_{21}=4,\quad l_{31}=a_{31}=-2,
$$

$$
u_{12}=\frac{a_{12}}{l_{11}}=\frac12,\qquad
u_{13}=\frac{a_{13}}{l_{11}}=\frac12.
$$

读法：第 1 列的 $\mathbf L$ 直接抄 $\mathbf A$ 的第 1 列；$\mathbf U$ 第 1 行是 $\mathbf A$ 第 1 行除以主元 $l_{11}=2$。

**第 2 阶段**（$s=2$，求和只有 $k=1$ 一项）：

$$
l_{22}=a_{22}-l_{21}u_{12}=-6-4\times\frac12=-8,
$$

$$
l_{32}=a_{32}-l_{31}u_{12}=7-(-2)\times\frac12=8,
$$

$$
u_{23}=\frac{a_{23}-l_{21}u_{13}}{l_{22}}=\frac{0-4\times\frac12}{-8}=\frac{-2}{-8}=\frac14.
$$

**第 3 阶段**（$s=3$，求和有 $k=1,2$ 两项；$\mathbf U$ 第 3 行没有待算元素）：

$$
l_{33}=a_{33}-(l_{31}u_{13}+l_{32}u_{23})
=2-\left((-2)\times\frac12+8\times\frac14\right)=2-(-1+2)=1.
$$

于是

$$
\mathbf L=\begin{bmatrix}2&0&0\\4&-8&0\\-2&8&1\end{bmatrix},
\qquad
\mathbf U=\begin{bmatrix}1&1/2&1/2\\0&1&1/4\\0&0&1\end{bmatrix},
$$

正是第 1 节用的那组矩阵。逐项验证两个位置：$a_{23}$ 应等于 $\mathbf L$ 第 2 行点乘 $\mathbf U$ 第 3 列：$4\times\frac12+(-8)\times\frac14=2-2=0$ ✓；$a_{32}$ 应等于 $\mathbf L$ 第 3 行点乘 $\mathbf U$ 第 2 列：$(-2)\times\frac12+8\times1=7$ ✓。

![A、L、U 三个矩阵的数值与三角结构](../assets/lu-structure.svg)

### 2.5 代码实操：Crout 分解

```python
def crout_lu(A, verbose=False):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    L = np.zeros((n, n))   # 下三角：对角线以上永远是 0
    U = np.eye(n)          # 上三角：对角线先全部设为 1（Crout 约定）
    for s in range(n):     # s 是 Python 下标；数学上这是第 s+1 阶段
        # 第一步：算 L 的第 s 列，从对角元往下
        for i in range(s, n):
            already = sum(L[i, k] * U[k, s] for k in range(s))
            L[i, s] = A[i, s] - already
        # 第二步：算 U 的第 s 行，从对角元右边开始
        for j in range(s + 1, n):
            already = sum(L[s, k] * U[k, j] for k in range(s))
            U[s, j] = (A[s, j] - already) / L[s, s]  # 除以本阶段主元
    return L, U
```

对照公式看代码：`range(s)` 对应求和 $k=1,\dots,s-1$（数学下标），因为 Python 的 `k` 从 0 数到 `s-1`，恰好是前 $s$ 个位置。例子 (a) 会逐阶段打印 $\mathbf L,\mathbf U$ 的半成品，与 2.4 节手算的每个阶段对照；最后打印重构误差 $\lVert\mathbf{LU}-\mathbf A\rVert=0$。

## 3 用分解解方程：为什么拆成两个三角方程组

### 3.1 推导

设 $\mathbf A=\mathbf{LU}$ 已算好，要解 $\mathbf A\mathbf x=\mathbf b$。把 $\mathbf A$ 换成 $\mathbf{LU}$：

$$
\mathbf{LU}\mathbf x=\mathbf b.
$$

矩阵乘法满足结合律，$\mathbf{LU}\mathbf x=\mathbf L(\mathbf U\mathbf x)$。令中间向量 $\mathbf y=\mathbf U\mathbf x$（维度核对：$\mathbf U$ 是 $n\times n$，$\mathbf x$ 是 $n\times1$，所以 $\mathbf y$ 是 $n\times1$），方程变成

$$
\mathbf L\mathbf y=\mathbf b,\qquad \mathbf U\mathbf x=\mathbf y.
$$

这就是第 1 节的两个三角方程组：先前代求 $\mathbf y$，再回代求 $\mathbf x$。整个求解不需要求 $\mathbf A^{-1}$——求逆既更贵（第 4.3 节），数值上也更不稳定（第 7 节），实际计算中几乎从不显式求逆。

主例子完整走一遍：$\mathbf b=(3,10,-5)^T$，第 1.1 节前代得 $\mathbf y=(1.5,-0.5,2)^T$，第 1.2 节回代得 $\mathbf x=(1,-1,2)^T$。代回原方程验证：$\mathbf A\mathbf x=(2-1+2,\;4+6+0,\;-2-7+4)^T=(3,10,-5)^T=\mathbf b$ ✓。

### 3.2 多个右端项：分解复用

分解 $\mathbf A=\mathbf{LU}$ 与右端项 $\mathbf b$ 无关。如果同一个 $\mathbf A$ 要配很多个 $\mathbf b$（例如反演中多个正则化参数试算、多个先验样本、两种极化的源），分解只做一次，每个新 $\mathbf b$ 只需一次前代加一次回代。

例子 (b) 中同一个 $\mathbf A$ 配三个右端项，解分别是 $(1,-1,2)^T$、$(0.75,1.5,-0.5)^T$、$(0.25,-0.5,1)^T$，残差全为零。把三个 $\mathbf b$ 并排成矩阵 $\mathbf B$、三个解并排成 $\mathbf X$，就是矩阵方程 $\mathbf A\mathbf X=\mathbf B$，算法逐列重复即可。

![分解一次、三角求解多次的流程](../assets/lu-solve-flow.svg)

### 3.3 代码实操：求解与复用

```python
def solve_crout(L, U, b):
    # Crout 约定：L 对角是主元（前代要除），U 对角是 1（回代不用除）
    y = forward_substitution(L, b)
    x = back_substitution(U, y, unit_diagonal=True)
    return x, y

# 多个右端项：分解在循环外只做一次
L, U = crout_lu(A_MAIN)
for j in range(B_many.shape[1]):       # 逐列取右端项
    x, _ = solve_crout(L, U, B_many[:, j])
```

看输出理解什么：例子 (b) 打印的三个解与最大残差。残差 $\mathbf b-\mathbf A\mathbf x$ 是检验解对不对的第一工具——它不需要知道真解，代回去算即可。

## 4 与消元法的关系：乘子、约定换算与计算量

### 4.1 消元乘子就是 Doolittle 约定的 $\mathbf L$

你熟悉的高斯消元法，其实就是在算 Doolittle 约定的 LU 分解。对主例子做消元：

第一步，用第 1 行消去第 2、3 行的第一个元素。乘子是 $m_{21}=4/2=2$（第 2 行减去 2 倍第 1 行）、$m_{31}=-2/2=-1$（第 3 行减去 $-1$ 倍第 1 行，即加上第 1 行）：

$$
\begin{bmatrix}2&1&1\\4&-6&0\\-2&7&2\end{bmatrix}
\longrightarrow
\begin{bmatrix}2&1&1\\0&-8&-2\\0&8&3\end{bmatrix}.
$$

第二步，用新的第 2 行消去第 3 行的第二个元素，乘子 $m_{32}=8/(-8)=-1$（第 3 行加上第 2 行）：

$$
\begin{bmatrix}2&1&1\\0&-8&-2\\0&8&3\end{bmatrix}
\longrightarrow
\begin{bmatrix}2&1&1\\0&-8&-2\\0&0&1\end{bmatrix}=\mathbf U_{\text{Doolittle}}.
$$

消元结束得到的上三角就是 Doolittle 的 $\mathbf U$；而把乘子按位置填进单位下三角，得到的就是 Doolittle 的 $\mathbf L$：

$$
\mathbf L_{\text{Doolittle}}=\begin{bmatrix}1&0&0\\2&1&0\\-1&-1&1\end{bmatrix},
\qquad
\mathbf U_{\text{Doolittle}}=\begin{bmatrix}2&1&1\\0&-8&-2\\0&0&1\end{bmatrix}.
$$

验证 $\mathbf L\mathbf U$ 的第 3 行：$-1\times(2,1,1)+(-1)\times(0,-8,-2)+1\times(0,0,1)=(-2,7,2)$ ✓，正是 $\mathbf A$ 的第 3 行。直观理解：$\mathbf L$ 记录了「消元时每行减去了主元行的几倍」，$\mathbf U$ 是消元的结果；$\mathbf A=\mathbf{LU}$ 说的是「把消元步骤倒着做回去，就能从 $\mathbf U$ 恢复 $\mathbf A$」。

### 4.2 两种约定的换算

比较主例子的两组分解：

$$
\mathbf L_{\text{Crout}}=\begin{bmatrix}2&0&0\\4&-8&0\\-2&8&1\end{bmatrix},
\;
\mathbf U_{\text{Crout}}=\begin{bmatrix}1&1/2&1/2\\0&1&1/4\\0&0&1\end{bmatrix};
\qquad
\mathbf L_{\text{Doolittle}}=\begin{bmatrix}1&0&0\\2&1&0\\-1&-1&1\end{bmatrix},
\;
\mathbf U_{\text{Doolittle}}=\begin{bmatrix}2&1&1\\0&-8&-2\\0&0&1\end{bmatrix}.
$$

主元序列 $(2,-8,1)$ 在两边出现的位置不同：Crout 放在 $\mathbf L$ 对角线，Doolittle 放在 $\mathbf U$ 对角线。换算公式：记 $\mathbf D_p=\operatorname{diag}(2,-8,1)$ 为主元对角矩阵，则

$$
\boxed{\;\mathbf L_{\text{Doolittle}}=\mathbf L_{\text{Crout}}\mathbf D_p^{-1},
\qquad
\mathbf U_{\text{Doolittle}}=\mathbf D_p\mathbf U_{\text{Crout}}\;}
$$

读法：$\mathbf L_{\text{Crout}}$ 的第 $k$ 列除以主元 $d_k$，得到 $\mathbf L_{\text{Doolittle}}$ 的第 $k$ 列（对角元因此变成 1）；$\mathbf U_{\text{Crout}}$ 的第 $k$ 行乘以 $d_k$，得到 $\mathbf U_{\text{Doolittle}}$ 的第 $k$ 行。例如 $\mathbf L_{\text{Crout}}$ 第 2 列 $(0,-8,8)^T$ 除以 $-8$ 得 $(0,1,-1)^T$ ✓。这正是 0 节里「列乘行除」缩放自由度的具体化：取 $\mathbf S=\mathbf D_p^{-1}$ 即可。

### 4.3 计算量：分解 $O(n^3)$，求解 $O(n^2)$

数一数消元的乘加次数。第 $s$ 阶段要更新右下角 $(n-s)\times(n-s)$ 的子矩阵，每个元素一次乘加（乘子乘主元行元素再相减），共 $(n-s)^2$ 次。总次数

$$
\sum_{s=1}^{n-1}(n-s)^2=\sum_{r=1}^{n-1}r^2=\frac{(n-1)n(2n-1)}{6}\approx\frac{n^3}{3}
$$

个乘加对；若乘法与加法各算一次浮点运算（flop），分解约 $2n^3/3$ flops。而一次前代中，算 $y_i$ 需要 $i-1$ 个乘加对，合计 $\sum_{i=1}^n(i-1)=n(n-1)/2\approx n^2/2$ 对；前代加回代约 $n^2$ 对，即 $2n^2$ flops。

具体数字（例子 (c) 的输出）：$n=100$ 时分解约 $6.7\times10^5$ flops、一次求解约 $2\times10^4$ flops，分解是求解的 33 倍；$n=1000$ 时是 333 倍。这就是「分解一次、复用多次」划算的量化理由，也是第 3.2 节流程图的意义。

![分解与三角求解的计算量对比](../assets/lu-cost.svg)

图中还画了显式求逆再相乘的约 $2n^3$ flops：比 LU 分解贵约 3 倍，且数值稳定性更差，所以「解方程先求逆」在计算上是双输。

## 5 主元为零或太小：部分选主元 $\mathbf{PA}=\mathbf{LU}$

### 5.1 零主元：可逆矩阵也可能分解失败

考虑

$$
\mathbf A=\begin{bmatrix}0&1\\1&0\end{bmatrix}.
$$

它把 $(x_1,x_2)$ 换成 $(x_2,x_1)$，显然可逆（逆就是它自己）。但 Crout 公式第一步就要算 $u_{12}=a_{12}/l_{11}=1/0$，除以零，分解失败。问题不在矩阵，而在顺序：第一行第一个元素恰好是零，没法当主元。

解决办法是先换行：交换两行后 $\mathbf A$ 变成单位阵，分解平凡。把行交换记录成置换矩阵 $\mathbf P$（每行每列恰好一个 1，其余为零；$\mathbf{PA}$ 就是按 $\mathbf P$ 的指示重排 $\mathbf A$ 的行），分解写成

$$
\boxed{\;\mathbf{PA}=\mathbf{LU}\;}
$$

求解时 $\mathbf A\mathbf x=\mathbf b$ 两边左乘 $\mathbf P$ 得 $\mathbf{PA}\mathbf x=\mathbf{Pb}$，即先解 $\mathbf L\mathbf y=\mathbf{Pb}$，再解 $\mathbf U\mathbf x=\mathbf y$。注意 $\mathbf b$ 也要跟着换行，这是最容易漏的一步。

### 5.2 小主元：不为零也危险

主元不为零但很小时，公式能算，数值却危险。看

$$
\mathbf A=\begin{bmatrix}\varepsilon&1\\1&1\end{bmatrix},
\qquad \varepsilon=10^{-12}.
$$

不换行消元：乘子 $m_{21}=1/\varepsilon=10^{12}$，消元后 $u_{22}=1-10^{12}\approx-10^{12}$。原本量级为 1 的数据被放大到 $10^{12}$，回代时又要靠两个大数相减消回来，有效数字在相减中大量丢失（这叫灾难性抵消）。先交换两行再消元：乘子变成 $\varepsilon/1=10^{-12}$，$u_{22}=1-\varepsilon\approx1$，全程没有大数出现。

规律是：**乘子越大，误差放大越严重**。部分选主元（partial pivoting）就是每一步在当前列的剩余行里挑绝对值最大的元素当主元，换到对角位置再消元。此时每个乘子满足

$$
\lvert m_{ik}\rvert=\frac{\lvert a_{ik}\rvert}{\lvert\text{主元}\rvert}\le1,
$$

因为分母是该列绝对值最大者。乘子被压在 1 以内，误差放大被有效抑制。这是几乎所有数值软件（LAPACK 的 `dgesv`、numpy 的 `solve`）的默认做法。

![小主元时乘子的爆炸与选主元的抑制](../assets/lu-pivoting.svg)

### 5.3 手算：主例子的选主元分解

对主例子 $\mathbf A$ 用 Doolittle 约定加部分选主元。第 1 列元素是 $(2,4,-2)$，绝对值最大的是第 2 行的 4，交换第 1、2 行：

$$
\mathbf{PA}=\begin{bmatrix}4&-6&0\\2&1&1\\-2&7&2\end{bmatrix}.
$$

消元乘子 $m_{21}=2/4=1/2$，$m_{31}=-2/4=-1/2$：

$$
\begin{bmatrix}4&-6&0\\2&1&1\\-2&7&2\end{bmatrix}
\longrightarrow
\begin{bmatrix}4&-6&0\\0&4&1\\0&4&2\end{bmatrix}.
$$

第 2 列剩余元素 $(4,4)$ 一样大，不用换行；乘子 $m_{32}=4/4=1$：

$$
\begin{bmatrix}4&-6&0\\0&4&1\\0&4&2\end{bmatrix}
\longrightarrow
\begin{bmatrix}4&-6&0\\0&4&1\\0&0&1\end{bmatrix}=\mathbf U.
$$

乘子填入单位下三角：

$$
\mathbf P=\begin{bmatrix}0&1&0\\1&0&0\\0&0&1\end{bmatrix},
\quad
\mathbf L=\begin{bmatrix}1&0&0\\1/2&1&0\\-1/2&1&1\end{bmatrix},
\quad
\mathbf U=\begin{bmatrix}4&-6&0\\0&4&1\\0&0&1\end{bmatrix}.
$$

求解：$\mathbf{Pb}=(10,3,-5)^T$（$\mathbf b$ 的前两个分量交换）；前代 $\mathbf L\mathbf y=\mathbf{Pb}$ 得 $y_1=10$，$y_2=3-\frac12\times10=-2$，$y_3=-5-(-\frac12\times10+1\times(-2))=2$；回代 $\mathbf U\mathbf x=\mathbf y$ 得 $x_3=2$，$x_2=(-2-1\times2)/4=-1$，$x_1=(10-(-6)(-1))/4=1$。与前面一致 $\mathbf x=(1,-1,2)^T$ ✓。注意主元变成了 $(4,4,1)$，与不选主元的 $(2,-8,1)$ 不同——换行改变了分解，但解不变。

一个实现细节：消元中途换行时，$\mathbf L$ 里已经存好的乘子也要跟着换行（代码里 `L[[k, pivot_row], :k]` 那一行）。漏掉这一步，$\mathbf{PA}=\mathbf{LU}$ 就对不上。

### 5.4 代码实操：选主元 LU

```python
def lu_partial_pivot(A):
    # 返回 P, L, U，使 P A = L U（Doolittle 约定）
    n = A.shape[0]
    U = A.copy()        # U 从 A 开始，消元后变成上三角
    L = np.eye(n)       # 严格下三角位置存消元乘子
    P = np.eye(n)       # 记录行交换
    for k in range(n - 1):
        pivot_row = k + int(np.argmax(np.abs(U[k:, k])))  # 当前列最大元
        if pivot_row != k:
            U[[k, pivot_row]] = U[[pivot_row, k]]
            P[[k, pivot_row]] = P[[pivot_row, k]]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]  # 乘子跟换
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]      # 乘子，绝对值不超过 1
            U[i, k:] -= L[i, k] * U[k, k:]   # 消元
            U[i, k] = 0.0
    return P, L, U
```

例子 (d) 先演示零主元矩阵上 Crout 报错、选主元成功，再复现 5.3 节手算，最后用 50 个随机 $8\times8$ 矩阵批量验证 $\mathbf{PA}=\mathbf{LU}$ 与求解残差，最大误差约 $1.6\times10^{-14}$（双精度舍入量级）。

## 6 对称矩阵：$LDL^T$ 分解与归纳证明

### 6.1 对称性给出 $u_{ij}=l_{ji}/l_{ii}$

若 $\mathbf A$ 对称（$a_{ij}=a_{ji}$），Crout 分解的 $\mathbf U$ 不再独立：对 $i<j$ 有

$$
\boxed{\;u_{ij}=\frac{l_{ji}}{l_{ii}}\;}
$$

即 $\mathbf U$ 第 $i$ 行的元素，由 $\mathbf L$ 第 $i$ 列对角线以下的元素除以主元 $l_{ii}$ 得到。证明正是你确认过的**按行号归纳**，这里完整写一遍。

固定 $i<j$。由分量公式 2.1 节，

$$
a_{ij}=\sum_{k=1}^{i-1}l_{ik}u_{kj}+l_{ii}u_{ij},
\qquad
a_{ji}=\sum_{k=1}^{i-1}l_{jk}u_{ki}+l_{ji},
$$

第二式最后一项是 $l_{ji}u_{ii}=l_{ji}$（Crout 约定 $u_{ii}=1$）。归纳假设是：结论对所有更靠前的行 $k<i$ 已成立。求和指标满足 $k<i<j$，于是把结论用在第 $k$ 行、列号分别取 $j$ 与 $i$，得到

$$
u_{kj}=\frac{l_{jk}}{l_{kk}},\qquad u_{ki}=\frac{l_{ik}}{l_{kk}}.
$$

代入求和项：$l_{ik}u_{kj}=l_{ik}l_{jk}/l_{kk}$，而 $l_{jk}u_{ki}=l_{jk}l_{ik}/l_{kk}$，两者逐项相等。由对称性 $a_{ij}=a_{ji}$，求和部分抵消，只剩 $l_{ii}u_{ij}=l_{ji}$，即 $u_{ij}=l_{ji}/l_{ii}$。归纳起点 $i=1$ 时求和为空，$a_{1j}=l_{11}u_{1j}$ 与 $a_{j1}=l_{j1}$ 直接给出结论。证明顺序与 2.3 节的计算顺序一致：第 $i$ 阶段只用前 $i-1$ 阶段的结果。

### 6.2 把主元抽出来：$\mathbf A=\bar{\mathbf L}\mathbf D\bar{\mathbf L}^T$

记主元对角矩阵 $\mathbf D=\operatorname{diag}(l_{11},\dots,l_{nn})$，再定义单位下三角 $\bar{\mathbf L}$：对角元为 1，严格下三角元 $\bar l_{ij}=l_{ij}/l_{jj}$（$i>j$，即 $\mathbf L$ 第 $j$ 列除以主元 $l_{jj}$）。于是 $\mathbf L=\bar{\mathbf L}\mathbf D$。而由 6.1 节，$u_{ij}=l_{ji}/l_{ii}=\bar l_{ji}$，即 $\mathbf U=\bar{\mathbf L}^T$。合起来：

$$
\mathbf A=\mathbf{LU}=\bar{\mathbf L}\mathbf D\bar{\mathbf L}^T.
$$

习惯上把横线去掉，写成 $\mathbf A=\mathbf{LDL}^T$。**警告**：这里的 $\mathbf L$ 是单位下三角的 $\bar{\mathbf L}$，不是 Crout 分解里那个对角线带主元的 $\mathbf L$。两种写法的 $\mathbf L$ 差一个主元缩放，混用是 $LDL^T$ 最常见的错误来源。

直接计算 $LDL^T$ 的分量公式（由 $a_{ii}$ 与 $a_{ji}$ 的分量式解出，推导与 2.2 节同理）：

$$
\boxed{\;d_i=a_{ii}-\sum_{k=1}^{i-1}\bar l_{ik}^{\,2}d_k,\qquad
\bar l_{ji}=\frac{\,a_{ji}-\sum_{k=1}^{i-1}\bar l_{jk}d_k\bar l_{ik}\,}{d_i}\quad(j>i)\;}
$$

计算顺序仍是逐列推进：第 $i$ 列先算 $d_i$，再算 $\bar l_{i+1,i},\dots,\bar l_{ni}$。只存 $\mathbf A$ 的下三角一半即可，存储与计算量都约为一般 LU 的一半。

### 6.3 手算对称例子

取

$$
\mathbf A=\begin{bmatrix}2&2&4\\2&5&7\\4&7&15\end{bmatrix}.
$$

- 第 1 列：$d_1=a_{11}=2$；$\bar l_{21}=a_{21}/d_1=1$；$\bar l_{31}=a_{31}/d_1=2$。
- 第 2 列：$d_2=a_{22}-\bar l_{21}^2d_1=5-1\times2=3$；$\bar l_{32}=(a_{32}-\bar l_{31}d_1\bar l_{21})/d_2=(7-2\times2\times1)/3=1$。
- 第 3 列：$d_3=a_{33}-(\bar l_{31}^2d_1+\bar l_{32}^2d_2)=15-(4\times2+1\times3)=4$。

于是

$$
\bar{\mathbf L}=\begin{bmatrix}1&0&0\\1&1&0\\2&1&1\end{bmatrix},
\qquad
\mathbf D=\operatorname{diag}(2,3,4).
$$

求解 $\mathbf A\mathbf x=\mathbf b$，$\mathbf b=(8,14,26)^T$，分三步：前代 $\bar{\mathbf L}\mathbf y=\mathbf b$ 得 $\mathbf y=(8,6,4)^T$；逐分量除 $\mathbf z=\mathbf y/\mathbf d=(4,2,1)^T$；回代 $\bar{\mathbf L}^T\mathbf x=\mathbf z$ 得 $\mathbf x=(1,1,1)^T$。代回验证：$\mathbf A(1,1,1)^T=(8,14,26)^T$ ✓。

### 6.4 $d_i$ 的符号、正定性与 Cholesky

$d_i$ 的符号携带重要信息（例子 (e) 的图）：

- **全部 $d_i>0$** 当且仅当 $\mathbf A$ 正定。此时可以开方，令 $\mathbf C=\bar{\mathbf L}\mathbf D^{1/2}$（$\bar{\mathbf L}$ 第 $k$ 列乘 $\sqrt{d_k}$），得到 Cholesky 分解 $\mathbf A=\mathbf{CC}^T$。上例 $\mathbf C$ 的对角元是 $(\sqrt2,\sqrt3,2)$。
- **$d_i$ 有正有负**说明 $\mathbf A$ 不定。例如 $\begin{bmatrix}2&1\\1&-1\end{bmatrix}$ 的 $d=(2,-3/2)$。$LDL^T$ 本身仍可继续（只要 $d_i\ne0$），Cholesky 则不行——这是 $LDL^T$ 比 Cholesky 适用面宽的原因。
- **某个 $d_i=0$** 时无主元 $LDL^T$ 中断。例如 $\begin{bmatrix}0&1\\1&0\end{bmatrix}$ 对称可逆，但 $d_1=0$。对称情形的选主元更讲究（要保持对称性，用 $1\times1$ 与 $2\times2$ 主元块，Bunch–Kaufman 算法），这里只需知道：对称不等于无主元分解一定存在。

![LDL^T 中 d 的符号与正定性](../assets/lu-ldlt-signs.svg)

### 6.5 代码实操：$LDL^T$ 与 Cholesky

```python
def ldlt(A):
    # A = L diag(d) L^T，L 单位下三角；前提：A 对称且每个 d_i != 0
    n = A.shape[0]
    L = np.eye(n)
    d = np.zeros(n)
    for i in range(n):  # 第 i 列（Python 下标）
        d[i] = A[i, i] - sum(L[i, k] ** 2 * d[k] for k in range(i))
        for j in range(i + 1, n):
            already = sum(L[j, k] * d[k] * L[i, k] for k in range(i))
            L[j, i] = (A[j, i] - already) / d[i]
    return L, d

# Cholesky 因子：L 的第 k 列乘 sqrt(d_k)（广播按列缩放）
C = L * np.sqrt(d)
```

例子 (e) 复现 6.3 节手算，并验证 $\lVert\mathbf{CC}^T-\mathbf A\rVert$ 在 $10^{-15}$ 量级。

## 7 数值稳定性：残差小不等于解准

### 7.1 三个概念：残差、后向误差、前向误差

计算机用有限位小数（双精度约 16 位十进制有效数字）做运算，每一步都有舍入。设算出的解是 $\hat{\mathbf x}$：

- **残差** $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$：代回方程差多少。可以直接算，是第一检查工具。
- **后向误差**：$\hat{\mathbf x}$ 恰好是某个微扰问题 $(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ 的精确解，$\lVert\Delta\mathbf A\rVert/\lVert\mathbf A\rVert$ 有多大。部分选主元 LU 的后向误差通常在机器精度量级（约 $10^{-16}$），这叫**后向稳定**。
- **前向误差** $\lVert\hat{\mathbf x}-\mathbf x\rVert/\lVert\mathbf x\rVert$：算出的解离真解多远。这才是我们真正关心的，但它由问题本身的敏感性决定，算法再好也救不了。

连接后向与前向误差的是**条件数** $\kappa(\mathbf A)=\lVert\mathbf A\rVert\,\lVert\mathbf A^{-1}\rVert\ge1$。一阶估计：

$$
\frac{\lVert\Delta\mathbf x\rVert}{\lVert\mathbf x\rVert}
\;\lesssim\;
\kappa(\mathbf A)\left(
\frac{\lVert\Delta\mathbf A\rVert}{\lVert\mathbf A\rVert}
+
\frac{\lVert\Delta\mathbf b\rVert}{\lVert\mathbf b\rVert}
\right).
$$

读法：输入数据的相对扰动，被条件数放大后成为解的相对误差。$\kappa\approx10^{12}$ 时，双精度的 $10^{-16}$ 舍入会被放大到 $10^{-4}$，解只剩约 4 位有效数字——这不是算法的错，是问题本身病态。

### 7.2 Hilbert 矩阵实验

Hilbert 矩阵 $H_{ij}=1/(i+j-1)$ 是著名的病态矩阵。例子 (f) 用选主元 LU 解 $\mathbf H\mathbf x=\mathbf H\mathbf 1$（真解是全 1 向量），结果节选：

| $n$ | 条件数 $\kappa$ | 相对真误差 | 相对残差 |
|---|---|---|---|
| 8 | $1.5\times10^{10}$ | $3.6\times10^{-7}$ | $2.4\times10^{-16}$ |
| 10 | $1.6\times10^{13}$ | $7.2\times10^{-5}$ | $1.7\times10^{-16}$ |
| 12 | $1.8\times10^{16}$ | $1.4\times10^{-1}$ | $1.6\times10^{-16}$ |

残差始终在机器精度量级（后向稳定），真误差却随条件数一路涨到 14%。这就是「残差小不等于解准」的具体含义：残差只证明 $\hat{\mathbf x}$ 解了一个邻近的问题，邻近问题的解离原问题的解多远，由条件数说了算。

![Hilbert 矩阵的残差与真误差](../assets/lu-hilbert.svg)

### 7.3 增长因子与选主元的保证

选主元抑制误差的量化指标是**增长因子**：消元过程中出现的最大元素绝对值与 $\mathbf A$ 原始最大元素绝对值之比。部分选主元下增长因子最坏可达 $2^{n-1}$（Wilkinson 矩阵能取到），但实际问题中极少出现，增长因子通常很小。完全选主元（在整个剩余子矩阵里挑最大元，同时换行换列）保证更强，但查找与换列的开销大，软件里很少默认使用。实际结论：**部分选主元 LU 是后向稳定的，这是它成为默认算法的根本原因**；剩下的误差由条件数决定，需要靠正则化、预条件或更高精度去处理，而不是换分解算法。

## 8 稀疏矩阵、填充与大地电磁里的位置

### 8.1 填充：零元变非零

大地电磁正演的系数矩阵 $\mathbf K$（见 [SSDR 三维反演](../mt/ssdr-3d-inversion.html)）是稀疏的：只有相邻棱边之间有非零耦合。但 $\mathbf L,\mathbf U$ 一般比 $\mathbf A$ 稠密——原本为零的位置在分解中变非零，叫**填充**（fill-in）。例子 (g) 的箭头矩阵只有第一行、第一列和对角线非零（13 个非零元），分解后 $\mathbf L,\mathbf U$ 各有 15 个非零元，下三角内部全被填满：

![箭头矩阵分解的填充](../assets/lu-fill-in.svg)

填充多少强烈依赖未知数的编号顺序：把箭头矩阵的中心变量排到最后，填充几乎消失。实际稀疏直接求解器（MUMPS、PARDISO、SuperLU 等）先用图论排序算法（嵌套剖分、近似最小度 AMD/COLAMD）重排未知数以减少填充，再做带选主元的 LU 或 $LDL^T$。三维 MT 问题规模大时填充仍可能爆炸，这正是 SSDR 降维、以及改用共轭梯度等迭代法的动机：迭代法只需矩阵-向量乘 $\mathbf K\mathbf v$，不产生填充。

### 8.2 在大地电磁反演中的三个位置

- **正演求解** $\mathbf K\mathbf e=\mathbf b$：$\mathbf K=\mathbf S+i\omega\mu_0\mathbf M_\sigma$ 是复对称矩阵（$\mathbf K^T=\mathbf K$，注意是转置不是共轭转置）。本章公式对复数照样成立，选主元时比较主元的模。同一频率、两种极化是两个右端项，分解复用（第 3.2 节）；模型更新后 $\mathbf K$ 改变，需要重新分解。
- **Gauss–Newton 步** $\mathbf H\Delta\mathbf m=-\nabla\Phi$：Hessian $\mathbf H=\mathbf J^T\mathbf C_d^{-1}\mathbf J+\mathbf C_m^{-1}$ 对称，且先验项 $\mathbf C_m^{-1}$ 正定时 $\mathbf H$ 正定，正是 $LDL^T$/Cholesky 的主场（见 [电磁贝叶斯反演](../bayes/mt-bayesian-inversion.html)）。$d_i$ 出现非正值是诊断信号：先验太弱或 Jacobian 有零空间方向，加正则化本质上就是把 $d_i$ 抬回正数。规模大时改用共轭梯度，只需 $\mathbf H\mathbf v$ 的乘积。
- **正规方程的代价**：$\kappa(\mathbf J^T\mathbf J)=\kappa(\mathbf J)^2$，条件数被平方（第 7.1 节的放大随之平方）。病态严重时，用 QR 或 SVD 分解 $\mathbf J$ 本身比组装正规方程再做 $LDL^T$ 更稳，代价是计算量更大。这是选算法时要在稳定性与速度之间做的权衡。

## 9 代码导读与练习

### 9.1 脚本结构

[lu_examples.py](../examples/lu_examples.py) 的组织与正文一一对应：

| 函数/例子 | 内容 | 对应正文 |
|---|---|---|
| `crout_lu` | Crout 分解，逐阶段打印 | 2.5 节 |
| `forward_substitution` / `back_substitution` | 前代与回代 | 1.3 节 |
| `solve_crout` | 两步求解 | 3.3 节 |
| `lu_partial_pivot` / `solve_pivot` | 选主元 $\mathbf{PA}=\mathbf{LU}$ | 5.4 节 |
| `ldlt` / `solve_ldlt` | 对称 $LDL^T$ | 6.5 节 |
| 例子 (a)–(g) | 主例子、复用、计算量、选主元、$d$ 符号、Hilbert、填充 | 各节配图 |

建议的实操顺序：先原样运行一遍对照正文数字；再把主例子 $\mathbf A$ 的某个元素改掉，预测主元如何变化后运行验证；最后把例子 (d) 的随机矩阵规模从 8 改到 50，看误差量级是否仍在 $10^{-14}$ 附近。

### 9.2 练习（先做再看答案）

1. 对 $\mathbf A=\begin{bmatrix}3&1\\6&5\end{bmatrix}$ 做 Crout 分解，并解 $\mathbf A\mathbf x=(4,11)^T$。
2. 把第 1 题的分解换算成 Doolittle 约定。
3. 对 $\mathbf A=\begin{bmatrix}0&2\\1&1\end{bmatrix}$ 做部分选主元分解，并解 $\mathbf A\mathbf x=(2,2)^T$。
4. 对对称矩阵 $\mathbf A=\begin{bmatrix}4&2\\2&3\end{bmatrix}$ 做 $LDL^T$ 分解，判断它是否正定。
5. $n=2000$ 时，LU 分解与一次三角求解各约多少 flops？分解是求解的多少倍？

<details>
<summary>参考答案</summary>

1. $l_{11}=3$，$l_{21}=6$，$u_{12}=1/3$，$l_{22}=5-6\times\frac13=3$。$\mathbf L=\begin{bmatrix}3&0\\6&3\end{bmatrix}$，$\mathbf U=\begin{bmatrix}1&1/3\\0&1\end{bmatrix}$。前代 $\mathbf y=(4/3,1)^T$，回代 $\mathbf x=(1,1)^T$。
2. 主元 $\mathbf D_p=\operatorname{diag}(3,3)$。$\mathbf L_{\text{Doolittle}}=\begin{bmatrix}1&0\\2&1\end{bmatrix}$，$\mathbf U_{\text{Doolittle}}=\begin{bmatrix}3&1\\0&3\end{bmatrix}$。
3. 第 1 列最大元是第 2 行的 1，交换两行：$\mathbf P=\begin{bmatrix}0&1\\1&0\end{bmatrix}$，$\mathbf{PA}=\begin{bmatrix}1&1\\0&2\end{bmatrix}$ 已是上三角，所以 $\mathbf L=\mathbf I$，$\mathbf U=\begin{bmatrix}1&1\\0&2\end{bmatrix}$。$\mathbf{Pb}=(2,2)^T$，回代得 $\mathbf x=(1,1)^T$。
4. $d_1=4$，$\bar l_{21}=2/4=1/2$，$d_2=3-(1/2)^2\times4=2$。$\bar{\mathbf L}=\begin{bmatrix}1&0\\1/2&1\end{bmatrix}$，$\mathbf D=\operatorname{diag}(4,2)$，$d$ 全正，故 $\mathbf A$ 正定。
5. 分解约 $2\times2000^3/3\approx5.3\times10^9$ flops；一次求解约 $2\times2000^2=8\times10^6$ flops；分解约为求解的 $667$ 倍。

</details>

## 10 速查表与常见误区

| 事项 | 公式/结论 |
|---|---|
| 分量形式 | $a_{ij}=\sum_{k=1}^{\min(i,j)}l_{ik}u_{kj}$ |
| Crout：$\mathbf L$ 第 $s$ 列 | $l_{is}=a_{is}-\sum_{k<s}l_{ik}u_{ks}$（$i\ge s$） |
| Crout：$\mathbf U$ 第 $s$ 行 | $u_{sj}=(a_{sj}-\sum_{k<s}l_{sk}u_{kj})/l_{ss}$（$j>s$） |
| 前代 | $y_i=(b_i-\sum_{k<i}l_{ik}y_k)/l_{ii}$ |
| 回代 | $x_i=(y_i-\sum_{k>i}u_{ik}x_k)/u_{ii}$ |
| 选主元 | $\mathbf{PA}=\mathbf{LU}$，先解 $\mathbf L\mathbf y=\mathbf{Pb}$，乘子绝对值 $\le1$ |
| 对称 | $u_{ij}=l_{ji}/l_{ii}$（归纳证明），$\mathbf A=\bar{\mathbf L}\mathbf D\bar{\mathbf L}^T$ |
| 计算量 | 分解约 $2n^3/3$ flops，求解约 $2n^2$ flops |
| 误差 | 残差小只说明后向稳定；真误差由条件数 $\kappa(\mathbf A)$ 放大 |

常见误区清单：

- **不看约定就套公式**：除法除以 $l_{ii}$ 还是 $u_{ii}$，取决于 Crout 还是 Doolittle。
- **选主元后忘记 $\mathbf b$ 也要换行**：解的是 $\mathbf L\mathbf y=\mathbf{Pb}$，不是 $\mathbf L\mathbf y=\mathbf b$。
- **中途换行时 $\mathbf L$ 的已存乘子没跟换**：$\mathbf{PA}=\mathbf{LU}$ 会对不上。
- **把 $LDL^T$ 的 $\mathbf L$ 与 Crout 的 $\mathbf L$ 混为一谈**：前者单位下三角，后者对角线带主元。
- **解方程先求逆**：更贵且更不稳定；分解加三角求解才是标准做法。
- **残差小就宣布解准确**：病态问题中残差在机器精度量级、真误差却很大的情况真实存在（第 7.2 节）。
- **数学下标与 Python 下标混用**：公式第 $s$ 阶段对应代码 `s-1`，求和上限差一位是最常见的翻译错误。

## 参考文献

- Golub, G. H., & Van Loan, C. F. *Matrix Computations*（4th ed.），第 3 章：LU 分解、选主元与增长因子的标准论述。
- Trefethen, L. N., & Bau, D. *Numerical Linear Algebra*，第 20–22 讲：LU 分解、选主元与稳定性的讲义式推导。
- Higham, N. J. *Accuracy and Stability of Numerical Algorithms*（2nd ed.），第 9 章：三角求解与 LU 分解的舍入误差分析。
- LAPACK `dgesv`/`dposv`/`dsysv` 文档：部分选主元 LU、Cholesky、对称不定 $LDL^T$ 的工业实现入口。

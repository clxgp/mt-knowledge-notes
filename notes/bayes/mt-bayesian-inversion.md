# 电磁贝叶斯反演及基础原理

> 本章以 ChatGPT/Codex 三个对话原文为准，完整保留：高斯分布密度公式推导、大地电磁贝叶斯反演整体框架、似然函数严格推导与数学期望从一维到矩阵的计算。仅做公式定界符与标题层级的网页适配，不删减推导。

## 对话原文：推导高斯分布密度公式


> **我的提问**：在这个new-chat中都是关于概率论，统计学内容，我想让你推导出高斯分布概率密度公式


## 高斯分布（正态分布）概率密度函数的推导

我们从最基本的概率论假设出发，逐步推导高斯分布的概率密度函数，并解释公式中每一项的数学意义。

最终我们要得到的公式是

$$
\boxed{
f(x)=\frac{1}{\sqrt{2\pi}\sigma}
\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right]
}
$$

其中

- $\mu$ 为数学期望（均值）
- $\sigma^2$ 为方差
- $\sigma$ 为标准差
- $x\in(-\infty,+\infty)$
- $\sigma>0$

我们主要解决三个问题。

1. 为什么高斯分布具有指数函数的形式？
2. 为什么指数部分是平方项，并且分母是 $2\sigma^2$？
3. 为什么前面存在系数 $\frac{1}{\sqrt{2\pi}\sigma}$？

---

## 一、从随机误差的几何性质出发

假设我们在二维平面上进行一次随机测量，真实位置位于坐标原点 $O(0,0)$，实际测量位置为 $P(x,y)$。

```text
                 y
                 ↑
                 │
                 │          ● P(x,y)
                 │        / │
                 │      /   │
                 │    / r   │ y
                 │  /       │
 ────────────────O──────────┴──────→ x
                 │     x
                 │
```

测量位置与真实位置之间的距离为

$$
r=\sqrt{x^2+y^2}
$$

设随机变量 $X$ 和 $Y$ 分别表示两个坐标方向上的测量误差。

我们引入两个核心假设。

### 1. 独立性

两个方向上的随机误差相互独立。

因此，根据联合概率密度函数的性质，有

$$
f_{X,Y}(x,y)=f_X(x)f_Y(y)
$$

### 2. 各向同性（旋转对称性）

假设测量误差没有任何优先方向，误差的联合概率密度只与距离原点的远近有关，与方向无关。

因此，两个方向上的边缘分布相同，记为

$$
f_X(x)=f(x)
$$

$$
f_Y(y)=f(y)
$$

同时，联合概率密度可以表示为

$$
f_{X,Y}(x,y)=g(x^2+y^2)
$$

这里使用 $r^2$ 作为自变量是为了方便后面的计算。

结合以上两个假设，可以得到

$$
\boxed{
f(x)f(y)=g(x^2+y^2)
}
$$

这就是整个推导的出发点。

**我们要寻找一个同时满足独立性和旋转对称性的概率密度函数。**

为了方便使用微积分，下面假设概率密度函数处处为正且连续可微。

---

## 二、推导指数函数的形式

由前面的公式

$$
f(x)f(y)=g(x^2+y^2)
\tag{1}
$$

分别对 $x$ 和 $y$ 求偏导数。

### 1. 对 $x$ 求偏导

等式左边为

$$
\frac{\partial}{\partial x}[f(x)f(y)]
=f'(x)f(y)
$$

等式右边利用复合函数求导法则，有

$$
\frac{\partial}{\partial x}g(x^2+y^2)
=2xg'(x^2+y^2)
$$

得到

$$
f'(x)f(y)=2xg'(x^2+y^2)
\tag{2}
$$

### 2. 对 $y$ 求偏导

同理可得

$$
f(x)f'(y)=2yg'(x^2+y^2)
\tag{3}
$$

### 3. 消去未知函数 $g$

将公式（2）乘以 $y$，公式（3）乘以 $x$，得到

$$
yf'(x)f(y)=xf(x)f'(y)
$$

两边同时除以 $xyf(x)f(y)$，其中 $x,y\neq0$，得到

$$
\boxed{
\frac{f'(x)}{xf(x)}
=
\frac{f'(y)}{yf(y)}
}
\tag{4}
$$

这是整个推导中非常关键的一步。

等式左边只与 $x$ 有关，等式右边只与 $y$ 有关，而 $x$ 和 $y$ 可以任意独立取值。

要使等式始终成立，两边必须等于同一个常数。

设该常数为 $C$，则

$$
\frac{f'(x)}{xf(x)}=C
$$

整理得到

$$
\frac{f'(x)}{f(x)}=Cx
$$

这就是一个一阶微分方程。

---

## 三、求解微分方程

由

$$
\frac{f'(x)}{f(x)}=Cx
$$

根据对数函数的求导性质

$$
\frac{\mathrm d}{\mathrm dx}\ln f(x)
=\frac{f'(x)}{f(x)}
$$

可得

$$
\frac{\mathrm d}{\mathrm dx}\ln f(x)=Cx
$$

两边同时积分

$$
\int\frac{f'(x)}{f(x)}\,\mathrm dx
=
\int Cx\,\mathrm dx
$$

得到

$$
\ln f(x)=\frac{C}{2}x^2+C_1
$$

两边同时取指数

$$
f(x)=e^{\frac{C}{2}x^2+C_1}
$$

利用指数函数的运算法则

$$
f(x)=e^{C_1}e^{\frac{C}{2}x^2}
$$

令

$$
A=e^{C_1}
$$

则有

$$
f(x)=Ae^{\frac{C}{2}x^2}
$$

由于概率密度函数必须满足归一化条件

$$
\int_{-\infty}^{+\infty}f(x)\,\mathrm dx=1
$$

因此

- 当 $C>0$ 时，积分发散；
- 当 $C=0$ 时，函数为正常数，积分发散；
- 当 $C<0$ 时，积分收敛。

所以必须有

$$
C<0
$$

为了方便后续推导，令

$$
a=-\frac{C}{2}>0
$$

最终得到

$$
\boxed{
f(x)=Ae^{-ax^2}
}
\tag{5}
$$

到这里，我们已经推导出了高斯分布最核心的函数形式。

**指数函数来自微分方程的求解，平方项来自对一次函数 $Cx$ 的积分。**

接下来需要确定两个未知参数 $A$ 和 $a$。

---

## 四、利用归一化条件确定系数 $A$

根据概率密度函数的基本性质

$$
\int_{-\infty}^{+\infty}f(x)\,\mathrm dx=1
$$

代入公式（5）

$$
\int_{-\infty}^{+\infty}Ae^{-ax^2}\,\mathrm dx=1
$$

即

$$
A\int_{-\infty}^{+\infty}e^{-ax^2}\,\mathrm dx=1
$$

因此

$$
A=
\frac{1}{
\displaystyle\int_{-\infty}^{+\infty}e^{-ax^2}\,\mathrm dx
}
$$

现在问题转化为如何计算下面这个积分。

$$
I=\int_{-\infty}^{+\infty}e^{-ax^2}\,\mathrm dx
$$

这个积分称为**高斯积分（Gaussian integral）**。

### 1. 将一重积分转化为二重积分

由于 $e^{-ax^2}$ 的原函数无法使用初等函数表示，我们采用一个非常巧妙的方法。

将积分平方

$$
I^2=
\left(\int_{-\infty}^{+\infty}e^{-ax^2}\,\mathrm dx\right)
\left(\int_{-\infty}^{+\infty}e^{-ay^2}\,\mathrm dy\right)
$$

根据二重积分的性质

$$
I^2=
\int_{-\infty}^{+\infty}
\int_{-\infty}^{+\infty}
e^{-ax^2}e^{-ay^2}\,\mathrm dx\,\mathrm dy
$$

合并指数项

$$
I^2=
\int_{-\infty}^{+\infty}
\int_{-\infty}^{+\infty}
e^{-a(x^2+y^2)}\,\mathrm dx\,\mathrm dy
$$

这里出现了 $x^2+y^2$，自然可以想到使用极坐标变换。

### 2. 进行极坐标变换

令

$$
\begin{cases}
x=r\cos\theta\\
y=r\sin\theta
\end{cases}
$$

则

$$
x^2+y^2=r^2
$$

极坐标变换的雅可比行列式为

$$
\begin{aligned}
J
&=
\begin{vmatrix}
\cos\theta & -r\sin\theta\\
\sin\theta & r\cos\theta
\end{vmatrix}\\
&=r\cos^2\theta+r\sin^2\theta\\
&=r
\end{aligned}
$$

因此面积微元为

$$
\mathrm dx\,\mathrm dy
=r\,\mathrm dr\,\mathrm d\theta
$$

积分区域为整个二维平面，因此

$$
0\leq r<+\infty
$$

$$
0\leq\theta<2\pi
$$

代入原积分

$$
I^2=
\int_0^{2\pi}
\int_0^{+\infty}
e^{-ar^2}r\,\mathrm dr\,\mathrm d\theta
$$

分离变量

$$
I^2=
\int_0^{2\pi}\mathrm d\theta
\int_0^{+\infty}re^{-ar^2}\,\mathrm dr
$$

即

$$
I^2=
2\pi\int_0^{+\infty}re^{-ar^2}\,\mathrm dr
$$

### 3. 计算径向积分

令

$$
u=ar^2
$$

则

$$
\mathrm du=2ar\,\mathrm dr
$$

即

$$
r\,\mathrm dr=\frac{1}{2a}\mathrm du
$$

代入得到

$$
I^2=
\frac{2\pi}{2a}
\int_0^{+\infty}e^{-u}\,\mathrm du
$$

由于

$$
\int_0^{+\infty}e^{-u}\,\mathrm du
=
\left[-e^{-u}\right]_0^{+\infty}
=1
$$

因此

$$
I^2=\frac{\pi}{a}
$$

因为 $I>0$，所以

$$
\boxed{
\int_{-\infty}^{+\infty}e^{-ax^2}\,\mathrm dx
=\sqrt{\frac{\pi}{a}}
}
$$

这就是著名的高斯积分公式。

### 4. 确定归一化系数

将高斯积分结果代回归一化条件

$$
A\sqrt{\frac{\pi}{a}}=1
$$

得到

$$
\boxed{
A=\sqrt{\frac{a}{\pi}}
}
$$

因此，概率密度函数变为

$$
\boxed{
f(x)=\sqrt{\frac{a}{\pi}}e^{-ax^2}
}
\tag{6}
$$

现在只剩下一个未知参数 $a$。

这一步也解释了为什么高斯分布公式中会出现圆周率 $\pi$，它来源于高斯积分计算中的极坐标角度积分。

---

## 五、利用方差的定义确定参数 $a$

### 1. 计算数学期望

根据连续型随机变量数学期望的定义

$$
E(X)=\int_{-\infty}^{+\infty}xf(x)\,\mathrm dx
$$

代入公式（6）

$$
E(X)=
\sqrt{\frac{a}{\pi}}
\int_{-\infty}^{+\infty}xe^{-ax^2}\,\mathrm dx
$$

由于

$$
xe^{-ax^2}
$$

是一个奇函数，并且积分区间关于原点对称，因此

$$
\boxed{E(X)=0}
$$

### 2. 计算方差

根据方差的定义

$$
\operatorname{Var}(X)
=E[(X-E(X))^2]
$$

由于 $E(X)=0$，所以

$$
\sigma^2=E(X^2)
$$

即

$$
\sigma^2=
\int_{-\infty}^{+\infty}x^2f(x)\,\mathrm dx
$$

代入概率密度函数

$$
\sigma^2=
\sqrt{\frac{a}{\pi}}
\int_{-\infty}^{+\infty}x^2e^{-ax^2}\,\mathrm dx
$$

下面利用分部积分法求解。

已知

$$
\mathrm d(e^{-ax^2})
=-2axe^{-ax^2}\,\mathrm dx
$$

因此

$$
xe^{-ax^2}\,\mathrm dx
=-\frac{1}{2a}\mathrm d(e^{-ax^2})
$$

于是

$$
\begin{aligned}
&\int_{-\infty}^{+\infty}x^2e^{-ax^2}\,\mathrm dx\\
={}&-\frac{1}{2a}
\int_{-\infty}^{+\infty}x\,\mathrm d(e^{-ax^2})
\end{aligned}
$$

利用分部积分公式

$$
\int u\,\mathrm dv=uv-\int v\,\mathrm du
$$

得到

$$
\begin{aligned}
&\int_{-\infty}^{+\infty}x^2e^{-ax^2}\,\mathrm dx\\
={}&-\frac{1}{2a}
\left[xe^{-ax^2}\right]_{-\infty}^{+\infty}\\
&+\frac{1}{2a}
\int_{-\infty}^{+\infty}e^{-ax^2}\,\mathrm dx
\end{aligned}
$$

由于指数衰减的速度快于多项式增长的速度，因此

$$
\lim_{x\to\pm\infty}xe^{-ax^2}=0
$$

所以第一项为零。

结合前面求出的高斯积分

$$
\int_{-\infty}^{+\infty}x^2e^{-ax^2}\,\mathrm dx
=
\frac{1}{2a}\sqrt{\frac{\pi}{a}}
$$

代回方差公式

$$
\sigma^2=
\sqrt{\frac{a}{\pi}}
\cdot\frac{1}{2a}
\sqrt{\frac{\pi}{a}}
$$

化简得到

$$
\boxed{\sigma^2=\frac{1}{2a}}
$$

因此

$$
\boxed{a=\frac{1}{2\sigma^2}}
$$

这就解释了为什么高斯分布的指数部分会出现 $2\sigma^2$。

### 3. 代回概率密度函数

由公式（6）

$$
f(x)=\sqrt{\frac{a}{\pi}}e^{-ax^2}
$$

将 $a=\frac{1}{2\sigma^2}$ 代入

$$
f(x)=
\sqrt{\frac{1}{2\pi\sigma^2}}
e^{-\frac{x^2}{2\sigma^2}}
$$

整理得到

$$
\boxed{
f(x)=\frac{1}{\sqrt{2\pi}\sigma}
e^{-\frac{x^2}{2\sigma^2}}
}
$$

此时，我们已经得到了**均值为零、方差为 $\sigma^2$ 的高斯分布**。

记作

$$
X\sim N(0,\sigma^2)
$$

---

## 六、推广到均值为 $\mu$ 的一般高斯分布

前面推导过程中，我们将随机误差的中心设置在了原点。

现在将分布中心平移至 $\mu$。

令新的随机变量

$$
Y=X+\mu
$$

根据数学期望的性质

$$
E(Y)=E(X)+\mu=\mu
$$

根据方差的性质

$$
\operatorname{Var}(Y)
=\operatorname{Var}(X+\mu)
=\sigma^2
$$

根据随机变量的概率密度变换公式

$$
f_Y(y)=f_X(y-\mu)
$$

得到

$$
f_Y(y)=
\frac{1}{\sqrt{2\pi}\sigma}
e^{-\frac{(y-\mu)^2}{2\sigma^2}}
$$

将自变量重新记为 $x$，最终得到一般高斯分布的概率密度函数。

$$
\boxed{\displaystyle
f(x;\mu,\sigma^2)
=
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(
-\frac{(x-\mu)^2}{2\sigma^2}
\right)
}
$$

其中

$$
-\infty<x<+\infty,\qquad
-\infty<\mu<+\infty,\qquad
\sigma>0
$$

记作

$$
\boxed{X\sim N(\mu,\sigma^2)}
$$

至此，高斯分布概率密度函数推导完成。

---

## 七、高斯分布公式中各部分的数学意义

我们重新观察最终的公式。

$$
f(x)=
\underbrace{\frac{1}{\sqrt{2\pi}\sigma}}_{\text{归一化系数}}
\cdot
\underbrace{\exp\left[
-\frac{1}{2}
\left(\frac{x-\mu}{\sigma}\right)^2
\right]}_{\text{控制概率密度的衰减}}
$$

| 组成部分 | 数学意义 | 推导来源 |
|---|---|---|
| $e$ | 描述指数衰减 | 微分方程求解 |
| $\mu$ | 控制分布中心的位置 | 随机变量平移 |
| $x-\mu$ | 表示偏离均值的程度 | 中心化 |
| $(x-\mu)^2$ | 保证左右对称 | 旋转对称性与独立性 |
| $\sigma^2$ | 控制分布的离散程度 | 方差定义 |
| $2$ | 使方差恰好等于 $\sigma^2$ | 二阶矩积分 |
| $\pi$ | 参与概率密度归一化 | 高斯积分 |
| $\frac{1}{\sqrt{2\pi}\sigma}$ | 保证曲线下总面积为 1 | 归一化条件 |

---

## 八、标准正态分布的由来

当

$$
\mu=0,\qquad \sigma^2=1
$$

时，一般高斯分布就变成了标准正态分布。

$$
\boxed{
\varphi(x)=\frac{1}{\sqrt{2\pi}}e^{-\frac{x^2}{2}}
}
$$

记作

$$
Z\sim N(0,1)
$$

对于任意高斯随机变量

$$
X\sim N(\mu,\sigma^2)
$$

通过标准化变换

$$
\boxed{Z=\frac{X-\mu}{\sigma}}
$$

就可以将其转化为标准正态分布。

因为

$$
E(Z)=\frac{E(X)-\mu}{\sigma}=0
$$

并且

$$
\operatorname{Var}(Z)
=\frac{\operatorname{Var}(X)}{\sigma^2}=1
$$

又由于高斯随机变量经过非退化线性变换后仍然服从高斯分布，因此

$$
Z\sim N(0,1)
$$

---

## 九、整个推导过程总结

$$
\boxed{\text{独立性}+\text{旋转对称性}}
$$

$$
\Downarrow
$$

$$
f(x)f(y)=g(x^2+y^2)
$$

$$
\Downarrow\quad\text{分别求偏导并分离变量}
$$

$$
\frac{f'(x)}{f(x)}=Cx
$$

$$
\Downarrow\quad\text{求解微分方程}
$$

$$
f(x)=Ae^{-ax^2}
$$

$$
\Downarrow\quad\text{归一化条件与高斯积分}
$$

$$
f(x)=\sqrt{\frac{a}{\pi}}e^{-ax^2}
$$

$$
\Downarrow\quad\text{利用方差定义}
$$

$$
a=\frac{1}{2\sigma^2}
$$

$$
\Downarrow
$$

$$
f(x)=\frac{1}{\sqrt{2\pi}\sigma}
e^{-\frac{x^2}{2\sigma^2}}
$$

$$
\Downarrow\quad\text{均值平移}
$$

$$
\boxed{\displaystyle
f(x)=\frac{1}{\sqrt{2\pi}\sigma}
e^{-\frac{(x-\mu)^2}{2\sigma^2}}
}
$$

---

## 十、更深层次的理解

高斯分布实际上有多种不同的推导方式，每一种方法揭示了它不同的数学性质。

| 推导方法 | 核心思想 | 所涉及的数学知识 |
|---|---|---|
| 本文的几何推导法 | 独立性与旋转对称性 | 微分方程、多重积分 |
| 最大熵原理 | 给定均值和方差时，高斯分布具有最大的微分熵 | 信息论、变分法 |
| 中心极限定理 | 大量独立同分布且具有有限正方差的随机变量之和，经标准化后趋于正态分布 | 特征函数、概率极限理论 |
| 二项分布极限法 | 从二项分布的渐近形式得到正态分布 | 斯特林公式、极限理论 |
| 测量误差推导法 | 算术平均值作为位置参数的最大似然估计 | 最大似然估计、微分方程 |

需要特别注意，**仅仅知道一个随机变量的均值和方差，并不能唯一确定它服从高斯分布。** 本文能够推导出高斯分布，关键在于引入了独立性和旋转对称性这两个假设。

后续在这个 `new-chat` 中，我们可以将概率论与数理统计作为一条连续的学习主线。涉及重要公式时，我会尽量从基本定义和假设出发，给出完整的数学推导，解释每一步的原因以及公式背后的物理意义和统计意义。


## 对话原文：梳理大地电磁贝叶斯反演


> **我的提问**：我对贝叶斯反演应用在大地电磁这方面很感兴趣，你能否列举贝叶斯反演公式，从最基本的理论推导，再到和神经网络的运用，和一维反演，二位反演，三维反演的应用，要求公式推导流畅严谨，每个数学符号要有对应解释


我将这个问题整理成了一份 **《大地电磁贝叶斯反演——从基础概率论到三维成像与神经网络》** 的系统学习讲义，共 11 章，包含公式推导、数学符号解释、物理意义、手算案例以及相关研究论文。

**[点击下载完整讲义（Markdown，包含 LaTeX 数学公式）](C:/Users/hyj/Documents/Codex/2026-07-09/new-chat/MT_Bayesian_Inversion.md)**

建议使用 Typora 或 Obsidian 打开，方便阅读数学公式和后续补充笔记。

下面我按照整个知识体系的逻辑，带你理解其中最核心的推导过程。

## 一、贝叶斯大地电磁反演的整体框架

首先，需要理解传统反演、贝叶斯反演和深度学习反演之间的数学联系。

```text
                    麦克斯韦方程组
                          │
                    大地电磁正演
                          │
                   d = F(m) + ε
                          │
              ┌───────────┴───────────┐
              │                       │
          数据误差分布              地质先验信息
              │                       │
          似然函数                  先验分布
           p(d|m)                   p(m)
              │                       │
              └───────────┬───────────┘
                          │
                      贝叶斯公式
                          │
                   后验分布 p(m|d)
                          │
         ┌────────────────┼────────────────┐
         │                │                │
      MAP估计          MCMC采样         变分推断
         │                │                │
     最优电阻率模型    后验模型集合      近似后验分布
                          │
                    不确定性分析
```

在这个框架下，神经网络可以参与正演计算、先验建模、反演求解以及后验概率分布学习。

## 二、从最基本的贝叶斯公式开始推导

### 2.1 条件概率

假设存在两个随机事件 $A$ 和 $B$。

根据条件概率的定义，

$$
P(A|B)=\frac{P(A\cap B)}{P(B)}
$$

同理，

$$
P(B|A)=\frac{P(A\cap B)}{P(A)}
$$

整理得到

$$
P(A\cap B)=P(A|B)P(B)
$$

$$
P(A\cap B)=P(B|A)P(A)
$$

因此，

$$
P(A|B)P(B)=P(B|A)P(A)
$$

最终得到贝叶斯公式

$$
\boxed{
P(A|B)=\frac{P(B|A)P(A)}{P(B)}
}
$$

各数学符号的含义如下。

| 数学符号 | 数学意义 | 大地电磁反演中的对应含义 |
|---|---|---|
| $A$ | 待推断事件 | 地下具有某种电阻率结构 |
| $B$ | 已知事件 | 获得某组大地电磁观测数据 |
| $P(A)$ | 先验概率 | 观测前对地下结构的认识 |
| $P(B\mid A)$ | 条件概率 | 给定地下模型产生该观测的可能性 |
| $P(B)$ | 边缘概率 | 综合所有可能模型后得到该观测的概率 |
| $P(A\mid B)$ | 后验概率 | 结合观测后对地下结构的认识 |
| $\cap$ | 交集 | 两个事件同时发生 |

### 2.2 从离散概率推广到连续模型

大地电磁反演中的电阻率通常是连续变量。

定义地下模型向量

$$
\mathbf m=
\begin{bmatrix}
m_1&m_2&\cdots&m_M
\end{bmatrix}^{T}
$$

定义观测数据向量

$$
\mathbf d=
\begin{bmatrix}
d_1&d_2&\cdots&d_N
\end{bmatrix}^{T}
$$

其中，

- $M$ 为地下模型参数数量。
- $N$ 为实数观测数据数量。
- $m_j$ 为第 $j$ 个模型参数。
- $d_k$ 为第 $k$ 个观测数据。
- $T$ 为矩阵转置。

根据联合概率密度的两种分解方式，

$$
p(\mathbf m,\mathbf d)
=
p(\mathbf d|\mathbf m)p(\mathbf m)
$$

$$
p(\mathbf m,\mathbf d)
=
p(\mathbf m|\mathbf d)p(\mathbf d)
$$

得到

$$
p(\mathbf m|\mathbf d)
=
\frac{
p(\mathbf d|\mathbf m)p(\mathbf m)
}{
p(\mathbf d)
}
$$

根据全概率公式，

$$
p(\mathbf d)
=
\int
p(\mathbf d|\mathbf m)
p(\mathbf m)
\,\mathrm d\mathbf m
$$

最终得到贝叶斯反演的基本公式。

$$
\boxed{
p(\mathbf m|\mathbf d)
=
\frac{
p(\mathbf d|\mathbf m)p(\mathbf m)
}{
\displaystyle
\int p(\mathbf d|\mathbf m)p(\mathbf m)
\,\mathrm d\mathbf m
}
}
$$

这是整个贝叶斯反演理论的核心。

由于给定观测数据后，分母与当前待求模型无关，因此在求 MAP 和常规后验采样时，可以写成

$$
\boxed{
p(\mathbf m|\mathbf d)
\propto
p(\mathbf d|\mathbf m)p(\mathbf m)
}
$$

即

$$
\boxed{
\text{后验分布}
\propto
\text{似然函数}\times\text{先验分布}
}
$$

其中 $\propto$ 表示正比关系。

---

## 三、大地电磁正演方程如何进入贝叶斯反演

### 3.1 麦克斯韦方程组

采用时间因子 $e^{i\omega t}$，在忽略位移电流、地下无外加体电流的情况下，

$$
\nabla\times\mathbf E
=
-i\omega\mu_0\mathbf H
$$

$$
\nabla\times\mathbf H
=
\sigma\mathbf E
$$

各符号解释如下。

| 符号 | 含义 | 单位 |
|---|---|---|
| $\mathbf E$ | 电场强度 | V/m |
| $\mathbf H$ | 磁场强度 | A/m |
| $\sigma$ | 电导率 | S/m |
| $\rho$ | 电阻率，$\rho=1/\sigma$ | Ω·m |
| $\mu_0$ | 真空磁导率 | H/m |
| $i$ | 虚数单位，$i^2=-1$ | 无量纲 |
| $\omega$ | 角频率，$\omega=2\pi f$ | rad/s |
| $f$ | 频率 | Hz |
| $t$ | 时间 | s |
| $\nabla\times$ | 旋度算子 | — |

对第一式除以磁导率并取旋度，

$$
\nabla\times
\left(
\frac{1}{\mu_0}
\nabla\times\mathbf E
\right)
=
-i\omega\nabla\times\mathbf H
$$

代入第二式，得到

$$
\boxed{
\nabla\times
\left(
\frac{1}{\mu_0}
\nabla\times\mathbf E
\right)
+i\omega\sigma\mathbf E=0
}
$$

这就是大地电磁三维电场正演的基本控制方程。

### 3.2 从电磁场得到阻抗

大地电磁阻抗张量满足

$$
\begin{bmatrix}
E_x\\
E_y
\end{bmatrix}
=
\begin{bmatrix}
Z_{xx}&Z_{xy}\\
Z_{yx}&Z_{yy}
\end{bmatrix}
\begin{bmatrix}
H_x\\
H_y
\end{bmatrix}
$$

其中 $x,y$ 为两个水平坐标方向，$Z_{xy}$ 等为复阻抗张量分量。

对于某一阻抗分量 $Z$，视电阻率和相位分别为

$$
\boxed{
\rho_a=\frac{|Z|^2}{\omega\mu_0}
}
$$

$$
\boxed{
\phi=
\operatorname{atan2}
\left(
\operatorname{Im}Z,
\operatorname{Re}Z
\right)
}
$$

其中，

- $\rho_a$ 为视电阻率。
- $\phi$ 为阻抗相位。
- $|Z|$ 为复阻抗的模。
- $\operatorname{Re}$ 和 $\operatorname{Im}$ 分别表示实部和虚部。
- $\operatorname{atan2}$ 为考虑象限的反正切函数。

因此，可以建立正演关系

$$
\boxed{
\mathbf d=\mathbf F(\mathbf m)+\boldsymbol\varepsilon
}
$$

| 符号 | 含义 |
|---|---|
| $\mathbf F$ | 大地电磁正演算子 |
| $\mathbf m$ | 地下电阻率模型参数 |
| $\mathbf d$ | 实际观测数据 |
| $\boldsymbol\varepsilon$ | 观测误差及所考虑的模型误差 |

在实际反演中，通常使用对数电阻率参数

$$
m_j=\ln\frac{\rho_j}{\rho_*}
$$

因此

$$
\rho_j=\rho_*e^{m_j}
$$

其中 $\rho_*=1\,\Omega\cdot\mathrm m$ 为参考电阻率。

这样既可以保证电阻率始终为正，也有利于处理跨越多个数量级的地下电阻率。

---

## 四、从高斯噪声推导似然函数

这是理解贝叶斯反演与传统大地电磁反演关系的关键。

### 4.1 单个观测数据

假设第 $k$ 个观测数据满足

$$
d_k=F_k(\mathbf m)+\varepsilon_k
$$

假设观测误差服从零均值高斯分布，

$$
\varepsilon_k\sim\mathcal N(0,s_k^2)
$$

其中 $s_k$ 为第 $k$ 个数据的误差标准差，$\mathcal N$ 表示高斯分布。

根据高斯概率密度公式，

$$
p(\varepsilon_k)
=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left(
-\frac{\varepsilon_k^2}{2s_k^2}
\right)
$$

将

$$
\varepsilon_k=d_k-F_k(\mathbf m)
$$

代入得到

$$
p(d_k|\mathbf m)
=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left[
-\frac{
(d_k-F_k(\mathbf m))^2
}{2s_k^2}
\right]
$$

### 4.2 多个独立观测数据

假设所有数据误差相互独立，则

$$
p(\mathbf d|\mathbf m)
=
\prod_{k=1}^{N}p(d_k|\mathbf m)
$$

整理得到

$$
\boxed{
p(\mathbf d|\mathbf m)
=
\left(
\prod_{k=1}^{N}
\frac{1}{\sqrt{2\pi}s_k}
\right)
\exp\left[
-\frac12
\sum_{k=1}^{N}
\frac{
(d_k-F_k(\mathbf m))^2
}{s_k^2}
\right]
}
$$

定义数据拟合项

$$
\Phi_d(\mathbf m)
=
\sum_{k=1}^{N}
\frac{
(d_k-F_k(\mathbf m))^2
}{s_k^2}
$$

则在误差标准差固定时，

$$
\boxed{
p(\mathbf d|\mathbf m)
\propto
\exp\left(-\frac12\Phi_d(\mathbf m)\right)
}
$$

由此可以看出，数据拟合误差越小，似然函数越大。

### 4.3 推广到协方差矩阵

对于误差相关的情况，引入数据误差协方差矩阵

$$
\mathbf C_d=
\begin{bmatrix}
s_1^2&C_{12}&\cdots&C_{1N}\\
C_{21}&s_2^2&\cdots&C_{2N}\\
\vdots&\vdots&\ddots&\vdots\\
C_{N1}&C_{N2}&\cdots&s_N^2
\end{bmatrix}
$$

其中 $C_{jk}$ 表示第 $j$ 个和第 $k$ 个数据误差的协方差。

多元高斯似然为

$$
\boxed{
\begin{aligned}
p(\mathbf d|\mathbf m)
={}&
\frac{1}{
(2\pi)^{N/2}|\mathbf C_d|^{1/2}
}\\
&\times
\exp\left[
-\frac12
(\mathbf d-\mathbf F(\mathbf m))^T
\mathbf C_d^{-1}
(\mathbf d-\mathbf F(\mathbf m))
\right]
\end{aligned}
}
$$

其中 $|\mathbf C_d|$ 为协方差矩阵的行列式，$\mathbf C_d^{-1}$ 为其逆矩阵。

---

## 五、先验分布与传统正则化的关系

假设地下模型服从多元高斯先验，

$$
\mathbf m\sim
\mathcal N(\mathbf m_0,\mathbf C_m)
$$

则

$$
p(\mathbf m)
=
\frac{1}{
(2\pi)^{M/2}|\mathbf C_m|^{1/2}
}
\exp\left[
-\frac12
(\mathbf m-\mathbf m_0)^T
\mathbf C_m^{-1}
(\mathbf m-\mathbf m_0)
\right]
$$

其中，

- $\mathbf m_0$ 为先验平均模型。
- $\mathbf C_m$ 为模型先验协方差矩阵。
- $\mathbf C_m^{-1}$ 为先验精度矩阵。

将似然函数和先验分布代入贝叶斯公式，

$$
p(\mathbf m|\mathbf d)
\propto
p(\mathbf d|\mathbf m)p(\mathbf m)
$$

得到

$$
p(\mathbf m|\mathbf d)
\propto
\exp\left[
-\frac12(\Phi_d+\Phi_m)
\right]
$$

其中

$$
\Phi_d=
(\mathbf d-\mathbf F(\mathbf m))^T
\mathbf C_d^{-1}
(\mathbf d-\mathbf F(\mathbf m))
$$

$$
\Phi_m=
(\mathbf m-\mathbf m_0)^T
\mathbf C_m^{-1}
(\mathbf m-\mathbf m_0)
$$

对后验概率密度取负对数，并假设协方差固定，

$$
-\ln p(\mathbf m|\mathbf d)
=
\frac12\Phi_d+
\frac12\Phi_m+C
$$

其中 $C$ 为与当前模型无关的常数。

最大后验估计（Maximum A Posteriori，MAP）为

$$
\mathbf m_{\mathrm{MAP}}
=
\arg\max_{\mathbf m}p(\mathbf m|\mathbf d)
$$

等价于

$$
\boxed{
\mathbf m_{\mathrm{MAP}}
=
\arg\min_{\mathbf m}
\left\{
\begin{aligned}
&\frac12
(\mathbf d-\mathbf F(\mathbf m))^T
\mathbf C_d^{-1}
(\mathbf d-\mathbf F(\mathbf m))
\\
+{}&
\frac12
(\mathbf m-\mathbf m_0)^T
\mathbf C_m^{-1}
(\mathbf m-\mathbf m_0)
\end{aligned}
\right\}
}
$$

这里的 $\arg\min$ 表示使目标函数取得最小值的模型参数。

### 5.1 与 ModEM 等传统反演方法的联系

传统的正则化反演目标函数常写为

$$
\Phi(\mathbf m)
=
\|\mathbf W_d
(\mathbf d-\mathbf F(\mathbf m))\|_2^2
+
\lambda
\|\mathbf W_m
(\mathbf m-\mathbf m_0)\|_2^2
$$

如果满足

$$
\mathbf C_d^{-1}
=
\mathbf W_d^T\mathbf W_d
$$

$$
\mathbf C_m^{-1}
=
\lambda\mathbf W_m^T\mathbf W_m
$$

那么在对应高斯假设和适当正定条件下，两者具有相同的最优解。

| 传统反演 | 贝叶斯反演中的解释 |
|---|---|
| 数据拟合项 | 负对数似然 |
| 模型约束项 | 负对数先验 |
| 初始参考模型 | 先验均值或参考中心 |
| 正则化参数 $\lambda$ | 先验约束强度 |
| 模型平滑矩阵 $\mathbf W_m$ | 先验空间结构的一部分 |
| 最优反演模型 | 最大后验模型 |
| 模型不确定性 | 后验分布的离散程度 |

**这意味着你此前学习的 ModEM、FEMTIC 等正则化反演理论，可以直接作为学习贝叶斯反演的数学基础。**

需要注意，如果平滑矩阵存在零空间，还需要对整体背景等未约束方向增加适当约束，才能对应正常归一化的高斯先验。

---

## 六、线性贝叶斯反演的解析解

这是整个贝叶斯反演中非常值得掌握的一组公式。

假设正演关系为线性，

$$
\mathbf d=\mathbf G\mathbf m+\boldsymbol\varepsilon
$$

其中 $\mathbf G$ 为 $N\times M$ 的线性正演矩阵。

后验目标函数为

$$
\begin{aligned}
\Phi(\mathbf m)
={}&
\frac12
(\mathbf d-\mathbf G\mathbf m)^T
\mathbf C_d^{-1}
(\mathbf d-\mathbf G\mathbf m)\\
&+
\frac12
(\mathbf m-\mathbf m_0)^T
\mathbf C_m^{-1}
(\mathbf m-\mathbf m_0)
\end{aligned}
$$

对模型求导，

$$
\begin{aligned}
\nabla_{\mathbf m}\Phi
={}&
-\mathbf G^T\mathbf C_d^{-1}
(\mathbf d-\mathbf G\mathbf m)\\
&+
\mathbf C_m^{-1}
(\mathbf m-\mathbf m_0)
\end{aligned}
$$

令梯度为零，

$$
\mathbf G^T\mathbf C_d^{-1}\mathbf G\mathbf m
+
\mathbf C_m^{-1}\mathbf m
=
\mathbf G^T\mathbf C_d^{-1}\mathbf d
+
\mathbf C_m^{-1}\mathbf m_0
$$

得到后验均值

$$
\boxed{
\begin{aligned}
\mathbf m_{\mathrm{post}}
={}&
(\mathbf G^T\mathbf C_d^{-1}\mathbf G
+\mathbf C_m^{-1})^{-1}\\
&\times
(\mathbf G^T\mathbf C_d^{-1}\mathbf d
+\mathbf C_m^{-1}\mathbf m_0)
\end{aligned}
}
$$

通过对目标函数配方，还可以得到后验协方差矩阵

$$
\boxed{
\mathbf C_{\mathrm{post}}
=
(\mathbf G^T\mathbf C_d^{-1}\mathbf G
+\mathbf C_m^{-1})^{-1}
}
$$

最终，

$$
\boxed{
p(\mathbf m|\mathbf d)
=
\mathcal N(
\mathbf m_{\mathrm{post}},
\mathbf C_{\mathrm{post}}
)
}
$$

这两个解析公式分别解决了两个问题。

- **地下模型最可能是什么样的？** 可以通过后验均值和 MAP 模型回答。
- **地下模型有多大的不确定性？** 可以通过后验协方差矩阵回答。

特别是

$$
\mathbf C_{\mathrm{post}}^{-1}
=
\underbrace{
\mathbf G^T\mathbf C_d^{-1}\mathbf G
}_{\text{观测数据贡献的信息}}
+
\underbrace{
\mathbf C_m^{-1}
}_{\text{先验贡献的信息}}
$$

这条公式非常直观地体现了贝叶斯反演的思想。

---

## 七、一维大地电磁贝叶斯反演

### 7.1 一维地下模型

一维情况下，假设电阻率只随深度变化，

$$
\rho=\rho(z)
$$

例如一个三层地球模型。

```text
地表 ──────────────────────────

           ρ₁ = 100 Ω·m
           h₁ = 500 m

     ──────────────────────────

           ρ₂ = 10 Ω·m
           h₂ = 1000 m

     ──────────────────────────

           ρ₃ = 1000 Ω·m
           无限半空间
```

如果电阻率和层厚均为未知参数，则模型向量可以写为

$$
\mathbf m=
\begin{bmatrix}
\ln(\rho_1/\rho_*)\\
\ln(\rho_2/\rho_*)\\
\ln(\rho_3/\rho_*)\\
\ln(h_1/h_*)\\
\ln(h_2/h_*)
\end{bmatrix}
$$

其中 $h_*$ 为参考长度。

### 7.2 一维阻抗递推公式

定义第 $j$ 层的传播常数

$$
k_j=\sqrt{\frac{i\omega\mu_0}{\rho_j}}
$$

定义特征阻抗

$$
\zeta_j=\sqrt{i\omega\mu_0\rho_j}
$$

对于最底部的第 $K$ 层无限半空间，

$$
Z_K=\zeta_K
$$

从下往上递推，

$$
\boxed{
Z_j=
\zeta_j
\frac{
Z_{j+1}+\zeta_j\tanh(k_jh_j)
}{
\zeta_j+Z_{j+1}\tanh(k_jh_j)
}
}
$$

其中，

- $K$ 为总层数。
- $j$ 为当前地层编号。
- $h_j$ 为当前层厚度。
- $Z_{j+1}$ 为下一层顶部向下看的阻抗。
- $\tanh$ 为双曲正切函数。

最终得到地表阻抗 $Z_1$，进而计算各频率的视电阻率和相位。

完整讲义中给出了该递推公式从麦克斯韦方程、层内通解到界面连续条件的详细推导。

### 7.3 一个可以手算的贝叶斯反演实例

假设地下为均匀半空间，则

$$
Z=\sqrt{i\omega\mu_0\rho}
$$

因此

$$
\rho_a=\rho
$$

定义

$$
m=\ln(\rho/\rho_*)
$$

$$
d=\ln(\rho_a^{\mathrm{obs}}/\rho_*)
$$

其中上标 $\mathrm{obs}$ 表示实际观测。

此时可以构造简单的线性问题

$$
d=m+\varepsilon
$$

设

$$
m\sim\mathcal N(m_0,\tau^2)
$$

$$
\varepsilon\sim\mathcal N(0,s^2)
$$

其中 $\tau$ 为先验标准差，$s$ 为观测误差标准差。

后验均值和方差为

$$
\boxed{
\mu_{\mathrm{post}}
=
\frac{
m_0/\tau^2+d/s^2
}{
1/\tau^2+1/s^2
}
}
$$

$$
\boxed{
v_{\mathrm{post}}
=
\frac{1}{
1/\tau^2+1/s^2
}
}
$$

假设教学数据如下。

| 参数 | 数值 |
|---|---:|
| 先验电阻率中位数 | 100 Ω·m |
| 观测视电阻率 | 25 Ω·m |
| 对数域先验标准差 | 0.4 |
| 对数域观测标准差 | 0.4 |

代入得到

$$
\mu_{\mathrm{post}}
=
\frac{\ln100+\ln25}{2}
=\ln50
$$

$$
v_{\mathrm{post}}=0.08
$$

将结果转换回电阻率域，

| 后验结果 | 数值 |
|---|---:|
| 后验中位数 | 50.00 Ω·m |
| 后验均值 | 52.04 Ω·m |
| 后验众数 | 46.16 Ω·m |
| 95%可信区间 | 28.72～87.04 Ω·m |

这里可以看到，贝叶斯反演能够同时给出模型估计和可信区间。

这个例子也揭示了一个容易被忽略的问题，**对数电阻率的后验均值取指数后，通常不等于电阻率的后验均值。**

### 7.4 一维跨维贝叶斯反演

如果连地下有多少层都无法事先确定，可以将层数也作为未知变量。

$$
\boxed{
p(K,\mathbf m_K|\mathbf d)
\propto
p(\mathbf d|K,\mathbf m_K)
p(\mathbf m_K|K)p(K)
}
$$

其中 $p(K)$ 为层数的先验概率，$\mathbf m_K$ 为给定层数下的模型参数。

这类问题可以采用可逆跳跃马尔可夫链蒙特卡洛方法（RJMCMC）求解。

代表论文为 [A reversible-jump Markov chain Monte Carlo algorithm for 1D inversion of magnetotelluric data，2018](https://doi.org/10.1016/j.cageo.2018.01.011)。

---

## 八、二维大地电磁贝叶斯反演

### 8.1 二维正演控制方程

假设 $x$ 方向为地质走向，$y$ 为测线方向，$z$ 为深度方向。

$$
\sigma=\sigma(y,z)
$$

$$
\frac{\partial}{\partial x}=0
$$

此时可以将电磁场分解为 TE 和 TM 两种模式。

#### TE 模式

电场平行地质走向，

$$
\boxed{
\frac{\partial^2E_x}{\partial y^2}
+
\frac{\partial^2E_x}{\partial z^2}
-i\omega\mu_0\sigma E_x=0
}
$$

对应阻抗

$$
Z_{\mathrm{TE}}=\frac{E_x}{H_y}
$$

#### TM 模式

磁场平行地质走向，

$$
\boxed{
\frac{\partial}{\partial y}
\left(
\rho\frac{\partial H_x}{\partial y}
\right)
+
\frac{\partial}{\partial z}
\left(
\rho\frac{\partial H_x}{\partial z}
\right)
-i\omega\mu_0H_x=0
}
$$

对应阻抗

$$
Z_{\mathrm{TM}}=\frac{E_y}{H_x}
$$

具体的坐标与相位约定可以参考[二维大地电磁 TE 模式正演与反演研究](https://academic.oup.com/gji/article/226/2/1250/6225806)。

### 8.2 二维模型参数化

假设二维网格为 $64\times64$，则

$$
M=64\times64=4096
$$

将二维电阻率模型展开，

$$
\mathbf m\in\mathbb R^{4096}
$$

其中 $\mathbb R^{4096}$ 表示4096维实数空间。

假设共有30个测点、20个频率，同时使用 TE、TM 模式的视电阻率和相位，则

$$
N=30\times20\times4=2400
$$

因此，正演映射可以表示为

$$
\mathbf F:
\mathbb R^{4096}
\longrightarrow
\mathbb R^{2400}
$$

这里已经存在模型参数数量超过观测数量的问题。

### 8.3 二维贝叶斯后验

当 TE、TM 两种模式误差相互独立时，

$$
\boxed{
p(\mathbf m|\mathbf d)
\propto
p(\mathbf d_{\mathrm{TE}}|\mathbf m)
p(\mathbf d_{\mathrm{TM}}|\mathbf m)
p(\mathbf m)
}
$$

可以进一步构造二维先验精度矩阵，

$$
\boxed{
\mathbf C_m^{-1}
=
\alpha\mathbf I+
\lambda_y\mathbf L_y^T\mathbf L_y+
\lambda_z\mathbf L_z^T\mathbf L_z
}
$$

其中，

| 符号 | 含义 |
|---|---|
| $\mathbf I$ | 单位矩阵 |
| $\alpha$ | 对背景模型的约束强度 |
| $\mathbf L_y$ | 水平方向差分矩阵 |
| $\mathbf L_z$ | 垂直方向差分矩阵 |
| $\lambda_y$ | 水平方向平滑权重 |
| $\lambda_z$ | 垂直方向平滑权重 |

如果给水平方向施加更强的平滑约束，就可以表达地下结构具有较大横向延伸尺度的先验认识。

二维贝叶斯反演的最终结果可以包含以下几类剖面。

- 后验平均电阻率剖面。
- 后验中位数电阻率剖面。
- 最大后验电阻率剖面。
- 后验标准差剖面。
- 低阻异常出现概率剖面。
- 主要电性界面深度的概率分布。

已有研究将跨维高斯过程、并行回火 MCMC 与 MARE2DEM 自适应有限元正演结合，实现了二维合成数据和实测数据的贝叶斯反演。

参考论文：[Two-dimensional Bayesian inversion of magnetotelluric data using trans-dimensional Gaussian processes，2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8102138/)。

---

## 九、三维大地电磁贝叶斯反演

三维情况下，

$$
\rho=\rho(x,y,z)
$$

一般需要求解完整的矢量电磁场方程，

$$
\nabla\times
\left(\mu_0^{-1}\nabla\times\mathbf E\right)
+i\omega\sigma\mathbf E=0
$$

经过有限元或有限差分离散后，可以写为

$$
\boxed{
\mathbf A(\mathbf m)\mathbf e=\mathbf b
}
$$

其中，

- $\mathbf A(\mathbf m)$ 为与地下电导率模型有关的离散系统矩阵。
- $\mathbf e$ 为离散电场未知量。
- $\mathbf b$ 为源项或边界条件产生的右端项。

在两个独立极化源下，计算水平电场和磁场矩阵，

$$
\mathbf E_h=
\begin{bmatrix}
E_x^{(1)}&E_x^{(2)}\\
E_y^{(1)}&E_y^{(2)}
\end{bmatrix}
$$

$$
\mathbf H_h=
\begin{bmatrix}
H_x^{(1)}&H_x^{(2)}\\
H_y^{(1)}&H_y^{(2)}
\end{bmatrix}
$$

其中上标 $(1),(2)$ 表示两个独立入射极化。

阻抗张量为

$$
\boxed{
\mathbf Z=\mathbf E_h\mathbf H_h^{-1}
}
$$

#### 三维反演的计算困难

假设地下反演网格为

$$
100\times100\times50
$$

则模型参数数量为

$$
M=500000
$$

如果显式存储完整的后验协方差矩阵，

$$
\mathbf C_{\mathrm{post}}
\in\mathbb R^{500000\times500000}
$$

采用双精度浮点数，仅存储该矩阵就需要约

$$
500000^2\times8
=2\times10^{12}\ \mathrm{bytes}
$$

即约 **2 TB**。

因此，三维贝叶斯反演通常需要考虑降维、矩阵隐式计算、伴随梯度、代理正演或变分推断等方法。

| 方法 | 主要思想 |
|---|---|
| MCMC | 通过随机采样探索后验 |
| HMC | 利用后验梯度引导采样 |
| Laplace Approximation | 在后验峰值附近构造高斯近似 |
| Reduced Order Model | 构建低计算成本的降阶正演 |
| SVGD | 用相互作用的粒子逼近后验 |
| Variational Inference | 通过优化逼近后验分布 |
| Neural Operator | 利用神经网络加速正演计算 |

已有三维研究包括[基于降阶模型的三维概率 MT 反演](https://academic.oup.com/gji/article/223/3/1837/5900140)，以及应用于中国东北五大连池火山区实测数据的[基于 Stein 变分梯度下降的三维 MT 贝叶斯反演](https://doi.org/10.1093/gji/ggag353)。

---

## 十、贝叶斯反演如何与神经网络结合

这一部分与你正在研究的深度学习大地电磁反演联系非常密切。

我建议重点理解以下五种技术路线。

| 技术路线 | 神经网络学习的对象 | 输出 |
|---|---|---|
| 直接深度学习反演 | $\mathbf d\rightarrow\mathbf m$ | 单个地下模型 |
| 神经网络代理正演 | $\mathbf m\rightarrow\mathbf d$ | 电磁响应 |
| 贝叶斯神经网络 BNN | $p(\mathbf w\mid\mathcal D)$ | 网络权重分布 |
| 条件归一化流 | $p(\mathbf m\mid\mathbf d)$ | 模型后验样本 |
| 神经网络变分推断 | $q_\theta(\mathbf m)$ | 近似后验分布 |

### 10.1 普通 U-Net 反演的数学本质

假设使用 U-Net 进行大地电磁反演，

$$
\hat{\mathbf m}
=
g_\theta(\mathbf d)
$$

其中，

- $g_\theta$ 为神经网络。
- $\theta$ 为网络权重和偏置。
- $\hat{\mathbf m}$ 为预测模型。

采用均方误差损失函数，

$$
\mathcal L_{\mathrm{MSE}}
=
\mathbb E
\left[
\|\mathbf m-g_\theta(\mathbf d)\|_2^2
\right]
$$

其中 $\mathbb E$ 表示数学期望。

对于固定的输入数据 $\mathbf d$，令

$$
\boldsymbol\mu_d
=
\mathbb E[\mathbf m|\mathbf d]
$$

将误差展开，

$$
\mathbf m-g_\theta(\mathbf d)
=
(\mathbf m-\boldsymbol\mu_d)
+
(\boldsymbol\mu_d-g_\theta(\mathbf d))
$$

平方并取条件期望，

$$
\begin{aligned}
&\mathbb E[
\|\mathbf m-g_\theta(\mathbf d)\|_2^2
|\mathbf d]\\
={}&
\mathbb E[
\|\mathbf m-\boldsymbol\mu_d\|_2^2
|\mathbf d]\\
&+
\|\boldsymbol\mu_d-g_\theta(\mathbf d)\|_2^2
\end{aligned}
$$

交叉项由于条件残差均值为零而消失。

因此，在训练分布、网络容量和优化均满足理想条件时，

$$
\boxed{
g_{\theta^*}(\mathbf d)
=
\mathbb E[\mathbf m|\mathbf d]
}
$$

其中 $\theta^*$ 为最优网络参数。

**普通采用 MSE 训练的 U-Net，本质上在学习训练分布下的后验条件均值。**

这也解释了为什么深度学习反演有时会出现异常体边界模糊、异常幅值减弱等现象。多个地质解释的平均结果可能具有这些特征。

### 10.2 神经网络代理正演与 MCMC

这条路线特别适合你正在关注的 EFDO、FNO、DeepONet 等神经算子。

首先训练神经网络逼近正演算子，

$$
\hat{\mathbf F}_\theta(\mathbf m)
\approx
\mathbf F(\mathbf m)
$$

训练目标为

$$
\mathcal L_{\mathrm{forward}}
=
\frac1B
\sum_{b=1}^{B}
\|
\hat{\mathbf F}_\theta(\mathbf m_b)
-
\mathbf F(\mathbf m_b)
\|_2^2
$$

其中 $B$ 为训练样本数量，$b$ 为样本编号。

然后代入贝叶斯反演，

$$
\boxed{
\begin{aligned}
p(\mathbf m|\mathbf d)
\approx{}&
\frac{1}{C}
p(\mathbf m)\\
&\times
\exp\left[
-\frac12
(\mathbf d-\hat{\mathbf F}_\theta(\mathbf m))^T
\mathbf C_d^{-1}
(\mathbf d-\hat{\mathbf F}_\theta(\mathbf m))
\right]
\end{aligned}
}
$$

其中 $C$ 为归一化常数。

实际流程如下。

```text
随机生成地下电阻率模型
            ↓
   有限元或有限差分正演
            ↓
     构建正演训练数据集
            ↓
       训练 EFDO/FNO
            ↓
      MCMC 提出候选模型
            ↓
       神经网络快速正演
            ↓
         计算似然函数
            ↓
       接受或拒绝候选模型
            ↓
         后验模型集合
```

这一方法需要特别关注代理正演误差。

假设代理误差协方差为 $\mathbf C_e$，并近似认为其与观测噪声独立，则可以构造

$$
\boxed{
\mathbf C_{\mathrm{total}}
=
\mathbf C_d+\mathbf C_e
}
$$

如果存在系统偏差，还应修正代理预测均值。完整讲义中进一步介绍了利用精确数值正演进行延迟接受校正的方法。

**与你目前研究方向高度相关的一篇论文**是 [Efficient 2-D trans-dimensional Bayesian inversion of MT data using an extended Fourier DeepONet Network，2026](https://doi.org/10.1093/gji/ggag134)。

这篇论文将 EFDO 与跨维贝叶斯反演结合起来，值得优先阅读。

### 10.3 神经网络直接学习后验分布

普通反演网络学习的是

$$
\mathbf d\longrightarrow\hat{\mathbf m}
$$

如果希望网络直接输出地下模型的概率分布，就可以构建条件密度网络，

$$
\boxed{
q_\theta(\mathbf m|\mathbf d)
\approx
p(\mathbf m|\mathbf d)
}
$$

其中 $q_\theta$ 为神经网络表示的近似后验分布。

引入 KL 散度，

$$
D_{\mathrm{KL}}(p\|q)
=
\int
p(\mathbf m)
\ln
\frac{p(\mathbf m)}{q(\mathbf m)}
\,\mathrm d\mathbf m
$$

其中 $D_{\mathrm{KL}}$ 用来衡量两个概率分布之间的差异。

目标是最小化

$$
\mathbb E_{\mathbf d}
\left[
D_{\mathrm{KL}}
\left(
p(\mathbf m|\mathbf d)
\|
q_\theta(\mathbf m|\mathbf d)
\right)
\right]
$$

展开并去掉与网络参数无关的项，可以得到训练损失函数

$$
\boxed{
\mathcal L_{\mathrm{NPE}}
=
-\frac1B
\sum_{b=1}^{B}
\ln q_\theta
(\mathbf m_b|\mathbf d_b)
}
$$

这种方法称为神经后验估计（Neural Posterior Estimation，NPE）。

### 10.4 利用归一化流生成多个反演模型

引入标准高斯随机变量

$$
\mathbf u\sim\mathcal N(\mathbf0,\mathbf I)
$$

建立可逆神经网络，

$$
\mathbf m=T_\theta(\mathbf u|\mathbf d)
$$

根据概率密度变量变换公式，

$$
\boxed{
\ln q_\theta(\mathbf m|\mathbf d)
=
\ln p_0(\mathbf u)
-
\ln\left|
\det
\frac{\partial T_\theta}{\partial\mathbf u}
\right|
}
$$

其中，

| 符号 | 含义 |
|---|---|
| $\mathbf u$ | 随机潜变量 |
| $p_0$ | 基础高斯概率密度 |
| $T_\theta$ | 条件可逆神经网络 |
| $\partial T_\theta/\partial\mathbf u$ | 网络变换的雅可比矩阵 |
| $\det$ | 行列式 |
| $q_\theta$ | 网络表示的条件后验密度 |

对于同一组大地电磁观测数据，可以不断改变随机潜变量，

$$
\mathbf m^{(1)}
=T_\theta(\mathbf u^{(1)}|\mathbf d)
$$

$$
\mathbf m^{(2)}
=T_\theta(\mathbf u^{(2)}|\mathbf d)
$$

$$
\vdots
$$

$$
\mathbf m^{(L)}
=T_\theta(\mathbf u^{(L)}|\mathbf d)
$$

从而生成 $L$ 个可能的地下电阻率模型。

这样就可以利用神经网络开展后验采样和不确定性分析。

### 10.5 变分贝叶斯反演

对于一组固定的实测数据，可以选择一个由神经网络参数化的概率分布 $q_\theta(\mathbf m)$，最小化

$$
D_{\mathrm{KL}}
\left(
q_\theta(\mathbf m)
\|
p(\mathbf m|\mathbf d)
\right)
$$

代入贝叶斯公式并整理，

$$
\begin{aligned}
D_{\mathrm{KL}}
={}&
\mathbb E_{q_\theta}
[\ln q_\theta(\mathbf m)]\\
&-
\mathbb E_{q_\theta}
[\ln p(\mathbf d|\mathbf m)]\\
&-
\mathbb E_{q_\theta}
[\ln p(\mathbf m)]\\
&+\ln p(\mathbf d)
\end{aligned}
$$

进一步得到证据下界（Evidence Lower Bound，ELBO），

$$
\boxed{
\mathcal L_{\mathrm{ELBO}}
=
\mathbb E_{q_\theta}
[\ln p(\mathbf d|\mathbf m)]
-
D_{\mathrm{KL}}
(q_\theta(\mathbf m)\|p(\mathbf m))
}
$$

由于

$$
\ln p(\mathbf d)
=
\mathcal L_{\mathrm{ELBO}}
+
D_{\mathrm{KL}}
(q_\theta\|p(\mathbf m|\mathbf d))
$$

且 KL 散度非负，因此最大化 ELBO 等价于最小化近似后验与真实后验之间的反向 KL 散度。

这为高维二维、三维大地电磁贝叶斯反演提供了一条可以使用梯度优化的求解路线。

---

## 十一、贝叶斯反演最终能够解决什么地质问题

假设经过采样得到 $L$ 个等权后验模型，

$$
\{
\mathbf m^{(1)},
\mathbf m^{(2)},
\ldots,
\mathbf m^{(L)}
\}
$$

### 11.1 后验平均电阻率

$$
\boxed{
\bar\rho_j
=
\frac1L
\sum_{l=1}^{L}\rho_j^{(l)}
}
$$

其中 $\rho_j^{(l)}$ 为第 $l$ 个样本中第 $j$ 个网格的电阻率。

### 11.2 后验标准差

$$
\boxed{
s_{\rho,j}
=
\sqrt{
\frac1{L-1}
\sum_{l=1}^{L}
(\rho_j^{(l)}-\bar\rho_j)^2
}
}
$$

标准差可以表征该位置电阻率的后验离散程度。

### 11.3 低阻异常出现概率

假设研究中将低于 $10\,\Omega\cdot\mathrm m$ 的区域定义为目标低阻异常，则

$$
\boxed{
P(\rho_j<10\,\Omega\cdot\mathrm m|\mathbf d)
\approx
\frac1L
\sum_{l=1}^{L}
\mathbf1
\left(
\rho_j^{(l)}<10\,\Omega\cdot\mathrm m
\right)
}
$$

其中 $\mathbf1$ 为指示函数，条件满足时取1，否则取0。

例如生成10000个后验模型后，

| 地下位置 | 满足低阻条件的样本数量 | 低阻后验概率 |
|---|---:|---:|
| A | 9800 | 98% |
| B | 7600 | 76% |
| C | 4900 | 49% |
| D | 1200 | 12% |

这些是教学示例数据。

对于实际地质解释，你还可以进一步研究低阻体的顶部埋深、底部埋深、体积、倾角以及两个低阻体之间的连通概率。

所有这些概率都依赖所使用的先验、数据质量和物理模型假设。

---

## 十二、结合你目前的研究方向，我建议的学习路线

结合你此前关注的 ModEM、FEMTIC、双分支 U-Net、EFDO 和大地电磁深度学习反演，我建议按照下面的顺序开展研究。

| 阶段 | 学习内容 | 建议完成的实验 |
|---|---|---|
| 第一阶段 | 贝叶斯公式、高斯分布 | 均匀半空间贝叶斯解析反演 |
| 第二阶段 | MCMC、Metropolis-Hastings | 一维三层电阻率反演 |
| 第三阶段 | RJMCMC | 一维未知层数反演 |
| 第四阶段 | 高斯过程、空间先验 | 二维低阻异常体反演 |
| 第五阶段 | EFDO、FNO | 二维神经网络代理正演 |
| 第六阶段 | 神经算子与 MCMC | 二维贝叶斯不确定性分析 |
| 第七阶段 | Normalizing Flow、NPE | 神经网络直接学习后验 |
| 第八阶段 | VI、SVGD、降阶方法 | 三维概率反演 |

如果从科研选题的角度考虑，我尤其建议关注以下三个方向。

#### 方向一：基于 EFDO 代理正演的二维跨维贝叶斯反演

核心公式为

$$
p(\mathbf m|\mathbf d)
\propto
p(\mathbf d|\hat{\mathbf F}_\theta(\mathbf m))
p(\mathbf m)
$$

重点研究代理误差传播、采样效率以及复杂地质结构的泛化能力。

#### 方向二：基于双分支 U-Net 与条件归一化流的大地电磁概率反演

可以将现有双分支 U-Net 改为条件特征提取器。

```text
       视电阻率数据          相位数据
             ↓                 ↓
         Encoder 1         Encoder 2
             └────────┬────────┘
                      ↓
                  多尺度融合
                      ↓
                  条件特征
                      │
随机高斯变量 ───→ Conditional Flow
                      ↓
               多个电阻率模型
                      ↓
                后验概率统计
```

这种结构可以充分利用你已有的双分支网络研究基础，同时引入地下模型多解性的概率表达。

#### 方向三：基于物理约束神经算子与变分推断的三维 MT 反演

将 Maxwell 方程、可微正演、神经算子和变分推断结合起来，重点研究三维高维模型的计算效率与不确定性校准。

---

## 十三、建议优先阅读的论文

| 年份 | 论文 | 推荐学习内容 |
|---|---|---|
| 2018 | [A reversible-jump Markov chain Monte Carlo algorithm for 1D inversion of magnetotelluric data](https://doi.org/10.1016/j.cageo.2018.01.011) | 一维 RJMCMC |
| 2020 | [A reduced order approach for probabilistic inversions of 3-D magnetotelluric data I](https://academic.oup.com/gji/article/223/3/1837/5900140) | 三维降阶贝叶斯反演 |
| 2021 | [Two-dimensional Bayesian inversion of magnetotelluric data using trans-dimensional Gaussian processes](https://pmc.ncbi.nlm.nih.gov/articles/PMC8102138/) | 二维跨维高斯过程 |
| 2021 | [A Reduced Order Approach for Probabilistic Inversions of 3D Magnetotelluric Data II](https://doi.org/10.1029/2021JB021962) | MT 与面波联合概率反演 |
| 2026 | [Efficient 2-D trans-dimensional Bayesian inversion of MT data using an extended Fourier DeepONet Network](https://doi.org/10.1093/gji/ggag134) | EFDO 与贝叶斯反演 |
| 2026 | [Three-dimensional magnetotelluric Bayesian inversion based on Stein variational gradient descent](https://doi.org/10.1093/gji/ggag353) | 三维变分贝叶斯反演 |

---

**最后，我认为学习整个贝叶斯大地电磁反演体系，最重要的是掌握下面四个公式。**

贝叶斯反演的基本思想

$$
\boxed{
p(\mathbf m|\mathbf d)
\propto
p(\mathbf d|\mathbf m)p(\mathbf m)
}
$$

高斯假设下的最大后验反演

$$
\boxed{
\mathbf m_{\mathrm{MAP}}
=
\arg\min_{\mathbf m}
(\Phi_d+\Phi_m)
}
$$

线性高斯问题的后验不确定性

$$
\boxed{
\mathbf C_{\mathrm{post}}
=
(\mathbf G^T\mathbf C_d^{-1}\mathbf G+
\mathbf C_m^{-1})^{-1}
}
$$

神经网络概率反演的核心目标

$$
\boxed{
q_\theta(\mathbf m|\mathbf d)
\approx
p(\mathbf m|\mathbf d)
}
$$

理解这四个公式之间的逻辑关系，就能够将传统正则化反演、贝叶斯采样、深度学习反演以及神经网络不确定性量化联系起来。

完整讲义还补充了高斯–牛顿迭代、Laplace 近似、MCMC 接受概率、三维伴随梯度及后验校准等推导。

**[下载完整《大地电磁贝叶斯反演》学习讲义](C:/Users/hyj/Documents/Codex/2026-07-09/new-chat/MT_Bayesian_Inversion.md)**


## 对话原文：梳理大地电磁贝叶斯反演 (2)


> **我的提问**：我对这一步感到好奇，为什么$$\
p(\varepsilon_k)\
\=\
\frac{1}{\sqrt{2\pi}s_k}\
\exp\left(\
-\frac{\varepsilon_k^2}{2s_k^2}\
\right)\
$$会变换为$$\
p(d_k|\mathbf m)\
\=\
\frac{1}{\sqrt{2\pi}s_k}\
\exp\left[\
-\frac{\
(d_k-F_k(\mathbf m))^2\
}{2s_k^2}\
\right]\
$$

<image name=[Image #1] path="C:\Users\hyj\AppData\Local\Temp\codex-clipboard-d263232c-2124-4b4d-bee3-64c800306a63.png">
</image>


你这个问题涉及贝叶斯反演中非常关键的一步。之前的推导中，我直接使用了“代入得到”，实际上这里省略了**随机变量变换、条件概率密度以及概率密度守恒**的数学过程。

你可能真正感到疑惑的是以下三个问题。

1. 为什么右边的 $\varepsilon_k$ 可以直接替换为 $d_k-F_k(\mathbf m)$？
2. 为什么左边的 $p(\varepsilon_k)$ 会变成 $p(d_k|\mathbf m)$？
3. 为什么变换之后，高斯分布前面的系数完全没有变化？

下面我们从最基础的概率论开始，严格推导这一步。

## 一、首先理解三个变量之间的关系

大地电磁观测方程为

$$
\boxed{
d_k=F_k(\mathbf m)+\varepsilon_k
}
$$

其中各个数学符号的含义为

| 数学符号 | 物理含义 | 数学性质 |
|---|---|---|
| $\mathbf m$ | 地下电阻率模型 | 待反演参数 |
| $F_k(\mathbf m)$ | 给定模型计算得到的第 $k$ 个正演响应 | 给定模型后为常数 |
| $d_k$ | 第 $k$ 个观测数据的取值 | 观测随机变量的一次实现 |
| $\varepsilon_k$ | 第 $k$ 个观测误差 | 随机变量 |
| $s_k$ | 第 $k$ 个观测误差标准差 | 此处假设为已知常数 |

为了更加严谨，下面用大写 $D_k$ 表示观测随机变量，用小写 $d_k$ 表示实际观测到的具体数值。

因此写成

$$
D_k=F_k(\mathbf m)+\varepsilon_k
$$

现在假设地下模型 $\mathbf m$ 已经给定。

那么对于一个确定的正演程序而言，

$$
F_k(\mathbf m)=c
$$

其中 $c$ 是一个确定的常数。

于是原来的问题可以简化为

$$
\boxed{
D_k=c+\varepsilon_k
}
$$

这实际上就是概率论中最基本的**随机变量平移问题**。

---

## 二、从最简单的高斯分布理解

假设一个随机变量 $X$ 服从高斯分布，

$$
X\sim\mathcal N(0,\sigma^2)
$$

其概率密度函数为

$$
p_X(x)=
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(-\frac{x^2}{2\sigma^2}\right)
$$

其中，

- $X$ 为随机变量。
- $x$ 为随机变量的具体取值。
- $p_X(x)$ 为随机变量 $X$ 在 $x$ 处的概率密度。
- $\sigma$ 为标准差。
- $\sigma^2$ 为方差。

现在构造一个新的随机变量

$$
Y=X+c
$$

那么

$$
X=Y-c
$$

我们想知道的是，新的随机变量 $Y$ 服从什么概率分布？

根据高斯分布的性质，

$$
\boxed{
Y\sim\mathcal N(c,\sigma^2)
}
$$

因此其概率密度函数为

$$
\boxed{
p_Y(y)=
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(
-\frac{(y-c)^2}{2\sigma^2}
\right)
}
$$

对比两个概率密度函数，

$$
p_X(x)=
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(-\frac{x^2}{2\sigma^2}\right)
$$

$$
p_Y(y)=
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(-\frac{(y-c)^2}{2\sigma^2}\right)
$$

可以发现，

$$
\boxed{
p_Y(y)=p_X(y-c)
}
$$

现在建立数学符号的对应关系。

| 普通概率论 | 大地电磁反演 |
|---|---|
| $X$ | $\varepsilon_k$ |
| $Y$ | $D_k$ |
| $c$ | $F_k(\mathbf m)$ |
| $\sigma$ | $s_k$ |
| $Y=X+c$ | $D_k=\varepsilon_k+F_k(\mathbf m)$ |
| $p_X(x)$ | 误差概率密度 |
| $p_Y(y)$ | 给定模型后的观测数据概率密度 |

于是自然得到

$$
\boxed{
p(d_k|\mathbf m)=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left[
-\frac{(d_k-F_k(\mathbf m))^2}{2s_k^2}
\right]
}
$$

但是，到这里我们只是利用了高斯分布的性质。下面进一步证明为什么这种性质成立。

---

## 三、严格推导方法一：利用累积分布函数

这是我最推荐你掌握的推导方式，因为它能够直接解释为什么左边的概率密度发生了变化。

### 3.1 累积分布函数的定义

假设连续随机变量 $X$ 的概率密度函数为 $p_X(x)$。

定义其累积分布函数（CDF）为

$$
\boxed{
G_X(x)=P(X\leq x)
}
$$

根据概率密度的定义，

$$
G_X(x)=
\int_{-\infty}^{x}p_X(u)\,\mathrm du
$$

其中 $u$ 为积分变量。

根据微积分基本定理，

$$
\boxed{
p_X(x)=\frac{\mathrm dG_X(x)}{\mathrm dx}
}
$$

也就是说，概率密度函数是累积分布函数的导数。

### 3.2 构建观测数据的条件累积分布函数

已知

$$
D_k=F_k(\mathbf m)+\varepsilon_k
$$

给定地下模型 $\mathbf m$，观测数据的条件累积分布函数为

$$
G_{D_k|\mathbf m}(d_k)
=
P(D_k\leq d_k|\mathbf m)
$$

将观测方程代入，

$$
=
P\left(
F_k(\mathbf m)+\varepsilon_k
\leq d_k
\mid\mathbf m
\right)
$$

将 $F_k(\mathbf m)$ 移到不等式右边，

$$
=
P\left(
\varepsilon_k\leq
d_k-F_k(\mathbf m)
\mid\mathbf m
\right)
$$

假设观测误差与地下模型相互独立，即给定模型不会改变误差分布，则

$$
=
P\left(
\varepsilon_k\leq
d_k-F_k(\mathbf m)
\right)
$$

根据误差累积分布函数的定义，

$$
\boxed{
G_{D_k|\mathbf m}(d_k)
=
G_{\varepsilon_k}
\left(
d_k-F_k(\mathbf m)
\right)
}
$$

这一行就是整个推导中最重要的步骤。

### 3.3 对累积分布函数求导

根据概率密度的定义，

$$
p(d_k|\mathbf m)
=
\frac{\partial}{\partial d_k}
G_{D_k|\mathbf m}(d_k)
$$

将上式代入，

$$
p(d_k|\mathbf m)
=
\frac{\partial}{\partial d_k}
G_{\varepsilon_k}
\left(
d_k-F_k(\mathbf m)
\right)
$$

根据复合函数求导的链式法则，

$$
\begin{aligned}
p(d_k|\mathbf m)
={}&
p_{\varepsilon_k}
\left(
d_k-F_k(\mathbf m)
\right)\\
&\times
\frac{\partial
[d_k-F_k(\mathbf m)]}
{\partial d_k}
\end{aligned}
$$

由于地下模型 $\mathbf m$ 已经给定，

$$
\frac{\partial F_k(\mathbf m)}
{\partial d_k}=0
$$

因此，

$$
\frac{\partial
[d_k-F_k(\mathbf m)]}
{\partial d_k}
=1
$$

最终得到

$$
\boxed{
p(d_k|\mathbf m)
=
p_{\varepsilon_k}
\left(
d_k-F_k(\mathbf m)
\right)
}
$$

注意，这个公式成立的条件是这里采用了加性误差，并且误差分布不依赖于模型。到这一步甚至还没有使用高斯分布假设。

### 3.4 代入高斯误差概率密度

假设

$$
\varepsilon_k\sim\mathcal N(0,s_k^2)
$$

则对于任意误差取值 $u$，有

$$
p_{\varepsilon_k}(u)
=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left(
-\frac{u^2}{2s_k^2}
\right)
$$

令

$$
u=d_k-F_k(\mathbf m)
$$

即可得到

$$
\begin{aligned}
p(d_k|\mathbf m)
&=
p_{\varepsilon_k}
\left(d_k-F_k(\mathbf m)\right)
\\\[6pt]
&=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left[
-\frac{
(d_k-F_k(\mathbf m))^2
}{2s_k^2}
\right]
\end{aligned}
$$

即

$$
\boxed{
p(d_k|\mathbf m)=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left[
-\frac{
(d_k-F_k(\mathbf m))^2
}{2s_k^2}
\right]
}
$$

至此，完整的数学推导就完成了。

---

## 四、严格推导方法二：利用随机变量变换与雅可比矩阵

这种推导方式对于你后续学习贝叶斯神经网络、归一化流（Normalizing Flow）非常重要。

### 4.1 随机变量变换的一般公式

假设

$$
Y=g(X)
$$

其中 $g$ 为单调、可微且可逆的函数。

则

$$
X=g^{-1}(Y)
$$

根据概率密度变换公式，

$$
\boxed{
p_Y(y)=
p_X(g^{-1}(y))
\left|
\frac{\mathrm dg^{-1}(y)}
{\mathrm dy}
\right|
}
$$

或者写为

$$
\boxed{
p_Y(y)=
p_X(x)
\left|
\frac{\mathrm dx}{\mathrm dy}
\right|
}
$$

其中

$$
\left|
\frac{\mathrm dx}{\mathrm dy}
\right|
$$

称为一维变量变换的雅可比因子。

它的作用是保证变换前后的概率质量守恒。

### 4.2 应用到大地电磁观测方程

原始观测方程为

$$
D_k=F_k(\mathbf m)+\varepsilon_k
$$

对于给定的 $\mathbf m$，反变换为

$$
\varepsilon_k=D_k-F_k(\mathbf m)
$$

因此依据随机变量变换公式，

$$
\begin{aligned}
p(d_k|\mathbf m)
={}&
p_{\varepsilon_k}
\left(d_k-F_k(\mathbf m)\right)
\\
&\times
\left|
\frac{\partial
[d_k-F_k(\mathbf m)]}
{\partial d_k}
\right|
\end{aligned}
$$

计算雅可比因子，

$$
\left|
\frac{\partial
[d_k-F_k(\mathbf m)]}
{\partial d_k}
\right|
=
|1-0|
=1
$$

所以

$$
\boxed{
p(d_k|\mathbf m)
=
p_{\varepsilon_k}
\left(d_k-F_k(\mathbf m)\right)
\times 1
}
$$

这也就解释了你截图中为什么前面的系数没有发生任何改变。

**因为随机变量只发生了平移，雅可比因子等于1。**

### 4.3 如果随机变量同时发生缩放呢？

假设观测方程变成

$$
D_k=F_k(\mathbf m)+2\varepsilon_k
$$

那么

$$
\varepsilon_k=
\frac{D_k-F_k(\mathbf m)}{2}
$$

雅可比因子为

$$
\left|
\frac{\partial\varepsilon_k}
{\partial D_k}
\right|
=\frac12
$$

因此

$$
p(d_k|\mathbf m)
=
\frac12
p_{\varepsilon_k}
\left(
\frac{d_k-F_k(\mathbf m)}{2}
\right)
$$

代入高斯分布，

$$
\boxed{
p(d_k|\mathbf m)
=
\frac{1}{2\sqrt{2\pi}s_k}
\exp\left[
-\frac{
(d_k-F_k(\mathbf m))^2
}{8s_k^2}
\right]
}
$$

此时就可以看到，概率密度函数前面的系数也发生了变化。

| 观测方程 | 雅可比因子 | 条件分布 |
|---|---:|---|
| $D_k=F_k+\varepsilon_k$ | $1$ | $\mathcal N(F_k,s_k^2)$ |
| $D_k=F_k+2\varepsilon_k$ | $1/2$ | $\mathcal N(F_k,4s_k^2)$ |
| $D_k=F_k+3\varepsilon_k$ | $1/3$ | $\mathcal N(F_k,9s_k^2)$ |
| $D_k=F_k+a\varepsilon_k$ | $1/|a|$ | $\mathcal N(F_k,a^2s_k^2)$ |

表中 $F_k$ 是 $F_k(\mathbf m)$ 的简写，$a$ 是非零常数。

所以，随机变量变换时不能总是直接代入，还需考虑雅可比因子。

---

## 五、为什么左边会出现条件概率 $p(d_k|\mathbf m)$？

我认为这可能是你最感到困惑的地方。

原来我们研究的是

$$
p(\varepsilon_k)
$$

表示误差的概率密度。

现在我们研究的是

$$
p(d_k|\mathbf m)
$$

表示在给定某个地下模型后，观测数据的概率密度。

之所以出现条件符号“$|\mathbf m$”，是因为观测数据的概率分布中心取决于地下模型。

例如，假设观测误差始终服从

$$
\varepsilon_k\sim\mathcal N(0,5^2)
$$

但不同地下模型产生不同的正演响应。

| 地下模型 | 正演响应 | 观测数据的条件分布 |
|---|---:|---|
| $\mathbf m_1$ | 50 | $\mathcal N(50,5^2)$ |
| $\mathbf m_2$ | 100 | $\mathcal N(100,5^2)$ |
| $\mathbf m_3$ | 150 | $\mathcal N(150,5^2)$ |

误差分布始终以0为中心，而观测数据的概率分布随着地下模型变化而平移。

从数学期望来看，

$$
\begin{aligned}
\mathbb E[D_k|\mathbf m]
&=
\mathbb E[
F_k(\mathbf m)+\varepsilon_k
|\mathbf m]\\
&=
F_k(\mathbf m)+
\mathbb E[\varepsilon_k|\mathbf m]\\
&=
F_k(\mathbf m)+0\\
&=
F_k(\mathbf m)
\end{aligned}
$$

从方差来看，

$$
\begin{aligned}
\operatorname{Var}(D_k|\mathbf m)
&=
\operatorname{Var}
(F_k(\mathbf m)+\varepsilon_k|\mathbf m)\\
&=
\operatorname{Var}(\varepsilon_k|\mathbf m)\\
&=s_k^2
\end{aligned}
$$

其中 $\mathbb E$ 表示数学期望，$\operatorname{Var}$ 表示方差。

因此结合高斯分布的平移性质，

$$
\boxed{
\varepsilon_k\sim\mathcal N(0,s_k^2)
}
$$

经过观测方程

$$
D_k=F_k(\mathbf m)+\varepsilon_k
$$

得到

$$
\boxed{
D_k|\mathbf m
\sim
\mathcal N(F_k(\mathbf m),s_k^2)
}
$$

可以看到，均值从0变为了 $F_k(\mathbf m)$，方差保持不变。

---

## 六、结合实际的大地电磁反演案例理解

假设某个测点在频率 $f=1\,\mathrm{Hz}$ 下，实际观测得到视电阻率

$$
d_k=100\ \Omega\cdot\mathrm m
$$

假设该数据的观测误差标准差为

$$
s_k=5\ \Omega\cdot\mathrm m
$$

这里为了方便理解，直接假设视电阻率域存在加性高斯误差。

现在我们有5个不同的地下电阻率模型。

通过正演程序计算得到

| 地下模型 | 正演视电阻率 $F_k(\mathbf m)$ | 观测值 $d_k$ | 残差 $d_k-F_k(\mathbf m)$ |
|---|---:|---:|---:|
| $\mathbf m_1$ | 100 | 100 | 0 |
| $\mathbf m_2$ | 105 | 100 | -5 |
| $\mathbf m_3$ | 110 | 100 | -10 |
| $\mathbf m_4$ | 115 | 100 | -15 |
| $\mathbf m_5$ | 120 | 100 | -20 |

上述数值单位均为 $\Omega\cdot\mathrm m$。

根据似然函数，

$$
p(d_k|\mathbf m)
=
\frac{1}{5\sqrt{2\pi}}
\exp\left[
-\frac{(100-F_k(\mathbf m))^2}{50}
\right]
$$

### 模型一

$$
F_k(\mathbf m_1)=100
$$

$$
\begin{aligned}
p(d_k|\mathbf m_1)
&=
\frac{1}{5\sqrt{2\pi}}
\exp\left(-\frac{0^2}{50}\right)\\
&=0.079788
\end{aligned}
$$

### 模型二

$$
F_k(\mathbf m_2)=105
$$

$$
\begin{aligned}
p(d_k|\mathbf m_2)
&=
\frac{1}{5\sqrt{2\pi}}
\exp\left(-\frac{(-5)^2}{50}\right)\\
&=0.048394
\end{aligned}
$$

### 模型三

$$
F_k(\mathbf m_3)=110
$$

$$
\begin{aligned}
p(d_k|\mathbf m_3)
&=
\frac{1}{5\sqrt{2\pi}}
\exp\left(-\frac{(-10)^2}{50}\right)\\
&=0.010798
\end{aligned}
$$

最终结果如下。

| 模型 | 残差绝对值 | 似然密度 | 相对于模型一的似然 |
|---|---:|---:|---:|
| $\mathbf m_1$ | 0 | 0.079788 | 100% |
| $\mathbf m_2$ | 5 | 0.048394 | 60.65% |
| $\mathbf m_3$ | 10 | 0.010798 | 13.53% |
| $\mathbf m_4$ | 15 | 0.000886 | 1.11% |
| $\mathbf m_5$ | 20 | 0.0000268 | 0.0335% |

这些似然密度的单位为 $(\Omega\cdot\mathrm m)^{-1}$，最后一列为无量纲的似然比。

这意味着，在给定的误差假设下，模型一对实际观测数据的解释能力明显强于模型五。

这里尤其需要注意，**似然密度和模型的后验概率是两个不同的概念**。只有进一步结合模型先验，才能进行完整的贝叶斯推断。

---

## 七、为什么这个公式又被称为似然函数？

这是贝叶斯反演理论中另一个非常重要的概念。

对于同一个数学表达式，

$$
\boxed{
p(d_k|\mathbf m)
=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left[
-\frac{(d_k-F_k(\mathbf m))^2}{2s_k^2}
\right]
}
$$

可以从两个角度进行理解。

#### 角度一：正演角度

固定地下模型 $\mathbf m$，让观测数据 $d_k$ 变化。

此时研究的是

$$
p(d_k|\mathbf m)
$$

即给定地下模型时，可能观测到什么样的数据。

它是关于数据的条件概率密度函数，并满足

$$
\int_{-\infty}^{+\infty}
p(d_k|\mathbf m)\,\mathrm dd_k=1
$$

#### 角度二：反演角度

固定已经观测到的数据 $d_k$，让地下模型 $\mathbf m$ 变化。

此时定义似然函数

$$
\boxed{
\mathcal L(\mathbf m;d_k)
=
p(d_k|\mathbf m)
}
$$

其中 $\mathcal L$ 表示似然函数。

它用于衡量不同地下模型对同一组观测数据的解释能力。

| 对比项目 | 正演角度 | 反演角度 |
|---|---|---|
| 固定量 | 地下模型 $\mathbf m$ | 实际观测 $d_k$ |
| 变化量 | 观测数据 $d_k$ | 地下模型 $\mathbf m$ |
| 数学表达式 | $p(d_k\mid\mathbf m)$ | $\mathcal L(\mathbf m;d_k)$ |
| 数学意义 | 条件概率密度函数 | 似然函数 |
| 是否对变化量归一化 | 是 | 一般不要求 |

贝叶斯反演进一步将似然函数与先验分布结合，

$$
p(\mathbf m|d_k)
=
\frac{
\mathcal L(\mathbf m;d_k)p(\mathbf m)
}{p(d_k)}
$$

从而得到地下模型的后验概率密度。

---

## 八、推广到多维大地电磁观测数据

理解了单个观测数据，推广到多维情况就非常自然了。

假设

$$
\mathbf D=\mathbf F(\mathbf m)+\boldsymbol\varepsilon
$$

其中误差向量服从多元高斯分布，

$$
\boldsymbol\varepsilon
\sim\mathcal N(\mathbf0,\mathbf C_d)
$$

其概率密度为

$$
p_{\boldsymbol\varepsilon}(\boldsymbol e)
=
\frac{1}{
(2\pi)^{N/2}|\mathbf C_d|^{1/2}
}
\exp\left(
-\frac12
\boldsymbol e^T
\mathbf C_d^{-1}
\boldsymbol e
\right)
$$

其中 $\boldsymbol e$ 表示误差向量的具体取值。

反变换为

$$
\boldsymbol e=\mathbf d-\mathbf F(\mathbf m)
$$

根据多维随机变量变换公式，

$$
p(\mathbf d|\mathbf m)
=
p_{\boldsymbol\varepsilon}
(\mathbf d-\mathbf F(\mathbf m))
\left|
\det
\frac{\partial\boldsymbol e}
{\partial\mathbf d}
\right|
$$

由于

$$
\frac{\partial\boldsymbol e}
{\partial\mathbf d}
=
\frac{\partial
[\mathbf d-\mathbf F(\mathbf m)]}
{\partial\mathbf d}
=
\mathbf I_N
$$

其中 $\mathbf I_N$ 为 $N$ 阶单位矩阵。

因此，

$$
|\det(\mathbf I_N)|=1
$$

最终得到

$$
\boxed{
\begin{aligned}
p(\mathbf d|\mathbf m)
={}&
\frac{1}{
(2\pi)^{N/2}|\mathbf C_d|^{1/2}
}\\
&\times\exp\left[
-\frac12
(\mathbf d-\mathbf F(\mathbf m))^T
\mathbf C_d^{-1}
(\mathbf d-\mathbf F(\mathbf m))
\right]
\end{aligned}
}
$$

这就是一维、二维、三维大地电磁贝叶斯反演中常见的多元高斯似然函数。

这里还有一个值得特别注意的地方。

$$
\underbrace{
\frac{\partial\boldsymbol e}{\partial\mathbf d}
}_{\text{概率密度变换的雅可比矩阵}}
=\mathbf I_N
$$

而

$$
\underbrace{
\frac{\partial\mathbf F(\mathbf m)}
{\partial\mathbf m}
}_{\text{大地电磁反演的灵敏度矩阵}}
=\mathbf J
$$

这两个矩阵虽然都叫雅可比矩阵，但求导对象和物理意义完全不同，后者一般并不等于单位矩阵。

---

## 九、总结你截图中的这一步

你截图中的公式实际上省略了以下完整过程。

$$
\boxed{
\begin{aligned}
&\varepsilon_k\sim\mathcal N(0,s_k^2)
\\\[6pt]
&\Downarrow\quad\text{建立观测方程}
\\\[6pt]
&D_k=F_k(\mathbf m)+\varepsilon_k
\\\[6pt]
&\Downarrow\quad\text{给定地下模型}
\\\[6pt]
&D_k|\mathbf m
\sim\mathcal N(F_k(\mathbf m),s_k^2)
\\\[6pt]
&\Downarrow\quad\text{随机变量变换}
\\\[6pt]
&p(d_k|\mathbf m)
=
p_{\varepsilon_k}
(d_k-F_k(\mathbf m))
\left|
\frac{\partial[d_k-F_k(\mathbf m)]}
{\partial d_k}
\right|
\\\[6pt]
&\Downarrow\quad\text{雅可比因子等于1}
\\\[6pt]
&p(d_k|\mathbf m)
=
p_{\varepsilon_k}
(d_k-F_k(\mathbf m))
\\\[6pt]
&\Downarrow\quad\text{代入高斯概率密度}
\\\[6pt]
&p(d_k|\mathbf m)
=
\frac{1}{\sqrt{2\pi}s_k}
\exp\left[
-\frac{(d_k-F_k(\mathbf m))^2}{2s_k^2}
\right]
\end{aligned}
}
$$

如果只记住一句话，我建议记住这一句。

**在给定地下电阻率模型的条件下，正演响应是一个确定值，观测数据的随机性来自观测误差。因此，观测数据的条件概率分布就是误差概率分布沿横轴平移一个正演响应量，分布的中心发生改变，形状和方差保持不变。**

这一步属于概率论中的随机变量变换，之后将得到的似然函数与先验分布相乘，才正式进入贝叶斯反演。


> **我的提问**：我好奇期望计算的方法，从一维到矩阵计算


这个问题非常值得深入理解。**数学期望（Mathematical Expectation）是贝叶斯反演、协方差矩阵、随机过程以及深度学习损失函数的数学基础。**

尤其是在大地电磁反演中，你会经常看到下面这些公式：

$$
\mathbb E[X]
$$

$$
\mathbb E[X^2]
$$

$$
\mathbb E[\mathbf x]
$$

$$
\mathbb E[\mathbf x\mathbf x^T]
$$

$$
\mathbb E[(\mathbf x-\boldsymbol\mu)
(\mathbf x-\boldsymbol\mu)^T]
$$

$$
\mathbb E[(\mathbf A\mathbf x+\mathbf b)
(\mathbf A\mathbf x+\mathbf b)^T]
$$

$$
\mathbb E[\mathbf m|\mathbf d]
$$

这些公式看起来越来越复杂，但它们都可以从最基础的一维数学期望推导出来。

下面我们按照以下顺序进行系统推导，每一步都解释数学符号、计算过程以及对应的物理意义。

---

## 一、数学期望的基本概念

### 1.1 什么是数学期望？

数学期望可以理解为按照概率进行加权平均。

假设有一个随机变量 $X$，它有三种可能的取值。

| 随机变量取值 $x_i$ | 出现概率 $p_i$ |
|---:|---:|
| 1 | 0.2 |
| 2 | 0.3 |
| 3 | 0.5 |

那么它的数学期望为

$$
\begin{aligned}
\mathbb E[X]
&=1\times0.2+2\times0.3+3\times0.5\\
&=0.2+0.6+1.5\\
&=2.3
\end{aligned}
$$

因此，

$$
\boxed{
\mathbb E[X]=2.3
}
$$

注意，随机变量 $X$ 只能取1、2、3，但它的期望可以是2.3。

这意味着期望并不一定是随机变量能够实际取得的某个值。

这一点对后面理解贝叶斯反演的后验平均模型非常重要。

### 1.2 离散型随机变量的数学期望

假设随机变量 $X$ 有 $N$ 个可能取值，

$$
X\in\{x_1,x_2,\cdots,x_N\}
$$

每个值对应的概率为

$$
P(X=x_i)=p_i
$$

满足

$$
\sum_{i=1}^{N}p_i=1
$$

那么数学期望定义为

$$
\boxed{
\mathbb E[X]
=
\sum_{i=1}^{N}x_ip_i
}
$$

展开得到

$$
\mathbb E[X]
=
x_1p_1+x_2p_2+\cdots+x_Np_N
$$

各个数学符号的含义如下。

| 符号 | 含义 |
|---|---|
| $\mathbb E$ | 数学期望算子 |
| $X$ | 随机变量 |
| $x_i$ | 随机变量的第 $i$ 个可能取值 |
| $p_i$ | 对应取值的概率 |
| $N$ | 可能取值的数量 |
| $\sum$ | 求和运算 |

如果所有取值出现的概率相同，

$$
p_i=\frac1N
$$

那么

$$
\mathbb E[X]
=
\frac1N\sum_{i=1}^{N}x_i
$$

这就变成了我们最熟悉的算术平均值。

因此，算术平均是等概率情况下数学期望的一种特殊形式。

---

## 二、连续型随机变量的数学期望

大地电磁反演中的电阻率、视电阻率、相位、层厚以及观测误差，通常都可以建模为连续随机变量。

因此，我们必须从离散求和推广到连续积分。

### 2.1 从求和推导到积分

假设连续随机变量 $X$ 的概率密度函数为

$$
p_X(x)
$$

满足归一化条件

$$
\int_{-\infty}^{+\infty}
p_X(x)\,\mathrm dx=1
$$

将实数轴划分为许多宽度为 $\Delta x$ 的小区间。

当区间足够小时，

$$
P(x_i\leq X<x_i+\Delta x)
\approx p_X(x_i)\Delta x
$$

代入离散期望的思想，

$$
\mathbb E[X]
\approx
\sum_{i=1}^{N}
x_ip_X(x_i)\Delta x
$$

当划分越来越细，同时积分范围扩展到整个实数轴时，在期望存在的条件下，得到

$$
\boxed{
\mathbb E[X]
=
\int_{-\infty}^{+\infty}
xp_X(x)\,\mathrm dx
}
$$

这就是连续型随机变量的数学期望公式。

其中，

- $x$ 为随机变量 $X$ 的可能取值。
- $p_X(x)$ 为 $X$ 的概率密度函数。
- $\mathrm dx$ 为无穷小积分区间。
- $p_X(x)\mathrm dx$ 表示对应微小区间内的近似概率质量。

### 2.2 一个简单的连续型期望计算

假设地下某个网格的电阻率 $\rho$ 服从均匀分布，

$$
\rho\sim U(10,100)
$$

其中 $U$ 表示均匀分布，电阻率单位为 $\Omega\cdot\mathrm m$。

概率密度函数为

$$
p(\rho)=
\begin{cases}
\displaystyle\frac1{90},
&10\leq\rho\leq100\\\[6pt]
0,&\text{其他情况}
\end{cases}
$$

根据数学期望的定义，

$$
\mathbb E[\rho]
=
\int_{-\infty}^{+\infty}
\rho p(\rho)\,\mathrm d\rho
$$

代入概率密度，

$$
=
\int_{10}^{100}
\rho\frac1{90}\,\mathrm d\rho
$$

将常数提出，

$$
=
\frac1{90}
\int_{10}^{100}\rho\,\mathrm d\rho
$$

积分得到

$$
=
\frac1{90}
\left[
\frac{\rho^2}{2}
\right]_{10}^{100}
$$

$$
=
\frac{100^2-10^2}{180}
$$

最终得到

$$
\boxed{
\mathbb E[\rho]=55\ \Omega\cdot\mathrm m
}
$$

---

## 三、高斯分布的数学期望如何计算

这一部分直接对应你上一个问题中的观测误差。

### 3.1 零均值高斯分布的期望

假设观测误差满足

$$
\varepsilon\sim\mathcal N(0,s^2)
$$

其中，

- $\varepsilon$ 为随机观测误差。
- $s$ 为误差标准差。
- $s^2$ 为误差方差。
- $\mathcal N$ 表示正态分布。

其概率密度函数为

$$
p_\varepsilon(e)
=
\frac1{\sqrt{2\pi}s}
\exp\left(-\frac{e^2}{2s^2}\right)
$$

这里用 $e$ 表示误差随机变量 $\varepsilon$ 的具体取值。

根据期望定义，

$$
\mathbb E[\varepsilon]
=
\int_{-\infty}^{+\infty}
e\,p_\varepsilon(e)\,\mathrm de
$$

代入高斯概率密度函数，

$$
=
\int_{-\infty}^{+\infty}
e
\frac1{\sqrt{2\pi}s}
\exp\left(-\frac{e^2}{2s^2}\right)
\,\mathrm de
$$

将常数提出积分号，

$$
=
\frac1{\sqrt{2\pi}s}
\int_{-\infty}^{+\infty}
e\exp\left(-\frac{e^2}{2s^2}\right)
\,\mathrm de
$$

注意，

$$
\exp\left(-\frac{e^2}{2s^2}\right)
$$

是偶函数，而 $e$ 是奇函数。

因此，

$$
e\exp\left(-\frac{e^2}{2s^2}\right)
$$

是奇函数。

奇函数在关于原点对称的区间上积分为零，因此

$$
\boxed{
\mathbb E[\varepsilon]=0
}
$$

也可以直接利用不定积分计算。

由于

$$
\frac{\mathrm d}{\mathrm de}
\exp\left(-\frac{e^2}{2s^2}\right)
=
-\frac{e}{s^2}
\exp\left(-\frac{e^2}{2s^2}\right)
$$

所以

$$
\begin{aligned}
\mathbb E[\varepsilon]
&=
-\frac{s^2}{\sqrt{2\pi}s}
\left[
\exp\left(-\frac{e^2}{2s^2}\right)
\right]_{-\infty}^{+\infty}\\
&=
-\frac{s^2}{\sqrt{2\pi}s}(0-0)\\
&=0
\end{aligned}
$$

这就从积分的角度证明了零均值高斯误差的数学期望为零。

### 3.2 非零均值高斯分布的期望

假设

$$
X\sim\mathcal N(\mu,\sigma^2)
$$

概率密度函数为

$$
p_X(x)
=
\frac1{\sqrt{2\pi}\sigma}
\exp\left[
-\frac{(x-\mu)^2}{2\sigma^2}
\right]
$$

其中 $\mu$ 为分布的均值参数，$\sigma$ 为标准差。

根据期望定义，

$$
\mathbb E[X]
=
\frac1{\sqrt{2\pi}\sigma}
\int_{-\infty}^{+\infty}
x
\exp\left[
-\frac{(x-\mu)^2}{2\sigma^2}
\right]\mathrm dx
$$

进行变量替换，

$$
u=x-\mu
$$

则

$$
x=u+\mu
$$

$$
\mathrm dx=\mathrm du
$$

代入得到

$$
\mathbb E[X]
=
\frac1{\sqrt{2\pi}\sigma}
\int_{-\infty}^{+\infty}
(u+\mu)
\exp\left(-\frac{u^2}{2\sigma^2}\right)
\mathrm du
$$

将积分拆开，

$$
\begin{aligned}
\mathbb E[X]
={}&
\frac1{\sqrt{2\pi}\sigma}
\int_{-\infty}^{+\infty}
u\exp\left(-\frac{u^2}{2\sigma^2}\right)
\mathrm du\\
&+
\frac{\mu}{\sqrt{2\pi}\sigma}
\int_{-\infty}^{+\infty}
\exp\left(-\frac{u^2}{2\sigma^2}\right)
\mathrm du
\end{aligned}
$$

第一项为奇函数积分，

$$
\frac1{\sqrt{2\pi}\sigma}
\int_{-\infty}^{+\infty}
u\exp\left(-\frac{u^2}{2\sigma^2}\right)
\mathrm du=0
$$

第二项根据概率密度归一化条件，

$$
\frac1{\sqrt{2\pi}\sigma}
\int_{-\infty}^{+\infty}
\exp\left(-\frac{u^2}{2\sigma^2}\right)
\mathrm du=1
$$

因此，

$$
\mathbb E[X]=0+\mu\times1
$$

最终得到

$$
\boxed{
\mathbb E[X]=\mu
}
$$

---

## 四、数学期望的基本运算性质

这一部分非常重要，后续所有矩阵期望的推导都依赖这些性质。

### 4.1 常数的期望

假设 $c$ 是一个确定的常数。

那么

$$
\mathbb E[c]
=
\int_{-\infty}^{+\infty}
c\,p_X(x)\,\mathrm dx
$$

由于 $c$ 与积分变量无关，

$$
=
c\int_{-\infty}^{+\infty}
p_X(x)\,\mathrm dx
$$

根据概率密度归一化，

$$
=c\times1
$$

所以

$$
\boxed{
\mathbb E[c]=c
}
$$

### 4.2 常数乘以随机变量

假设

$$
Y=aX
$$

其中 $a$ 为常数。

则

$$
\begin{aligned}
\mathbb E[aX]
&=
\int_{-\infty}^{+\infty}
axp_X(x)\,\mathrm dx\\
&=
a\int_{-\infty}^{+\infty}
xp_X(x)\,\mathrm dx\\
&=
a\mathbb E[X]
\end{aligned}
$$

因此，

$$
\boxed{
\mathbb E[aX]=a\mathbb E[X]
}
$$

### 4.3 随机变量的线性变换

假设

$$
Y=aX+b
$$

其中 $a,b$ 均为常数。

则

$$
\begin{aligned}
\mathbb E[Y]
&=
\mathbb E[aX+b]\\
&=
\int_{-\infty}^{+\infty}
(ax+b)p_X(x)\,\mathrm dx\\
&=
a\int_{-\infty}^{+\infty}
xp_X(x)\,\mathrm dx\\
&\quad+
b\int_{-\infty}^{+\infty}
p_X(x)\,\mathrm dx
\end{aligned}
$$

因此，

$$
\boxed{
\mathbb E[aX+b]=a\mathbb E[X]+b
}
$$

### 4.4 两个随机变量相加

对于两个随机变量 $X,Y$，

$$
\boxed{
\mathbb E[X+Y]
=
\mathbb E[X]+\mathbb E[Y]
}
$$

推广到多个随机变量，

$$
\boxed{
\mathbb E
\left[
\sum_{i=1}^{N}a_iX_i
\right]
=
\sum_{i=1}^{N}a_i\mathbb E[X_i]
}
$$

这里 $a_i$ 为确定的系数。

**期望的线性性质不要求随机变量相互独立。**

即使 $X$ 和 $Y$ 高度相关，上述加法公式仍然成立，只要相关期望存在。

### 4.5 两个随机变量相乘

对于两个随机变量，

$$
\mathbb E[XY]
$$

需要利用它们的联合概率密度进行计算，

$$
\boxed{
\mathbb E[XY]
=
\int_{-\infty}^{+\infty}
\int_{-\infty}^{+\infty}
xy\,p_{X,Y}(x,y)
\,\mathrm dx\,\mathrm dy
}
$$

其中 $p_{X,Y}(x,y)$ 为联合概率密度。

假设 $X,Y$ 相互独立，则

$$
p_{X,Y}(x,y)=p_X(x)p_Y(y)
$$

所以

$$
\begin{aligned}
\mathbb E[XY]
&=
\int\int xyp_X(x)p_Y(y)
\,\mathrm dx\,\mathrm dy\\
&=
\left(\int xp_X(x)\,\mathrm dx\right)
\left(\int yp_Y(y)\,\mathrm dy\right)\\
&=
\mathbb E[X]\mathbb E[Y]
\end{aligned}
$$

因此，相互独立时，

$$
\boxed{
\mathbb E[XY]=\mathbb E[X]\mathbb E[Y]
}
$$

但一般情况下，

$$
\boxed{
\mathbb E[XY]\neq
\mathbb E[X]\mathbb E[Y]
}
$$

这一点是后面理解协方差矩阵的关键。

---

## 五、一维随机变量的二阶矩与方差

### 5.1 随机变量函数的期望

假设

$$
Y=g(X)
$$

则

$$
\boxed{
\mathbb E[g(X)]
=
\int_{-\infty}^{+\infty}
g(x)p_X(x)\,\mathrm dx
}
$$

这里 $g$ 表示作用于随机变量的函数。

例如，当

$$
g(X)=X^2
$$

就有

$$
\boxed{
\mathbb E[X^2]
=
\int_{-\infty}^{+\infty}
x^2p_X(x)\,\mathrm dx
}
$$

称为二阶原点矩。

类似地，

$$
\mathbb E[X^3]
=
\int_{-\infty}^{+\infty}
x^3p_X(x)\,\mathrm dx
$$

更一般地，

$$
\boxed{
\mathbb E[X^n]
=
\int_{-\infty}^{+\infty}
x^np_X(x)\,\mathrm dx
}
$$

其中 $n$ 为正整数，表示矩的阶数。

### 5.2 为什么需要方差？

假设有两组电阻率反演结果，每个样本具有相同权重。

| 样本编号 | 模型组 A | 模型组 B |
|---|---:|---:|
| 1 | 98 | 10 |
| 2 | 99 | 50 |
| 3 | 100 | 100 |
| 4 | 101 | 150 |
| 5 | 102 | 190 |
| 平均值 | 100 | 100 |

两组模型的平均电阻率均为

$$
100\ \Omega\cdot\mathrm m
$$

但模型组 B 的不确定性明显更大。

因此，我们需要一个能够描述随机变量围绕期望值波动程度的数学量。

定义方差为

$$
\boxed{
\operatorname{Var}(X)
=
\mathbb E[(X-\mathbb E[X])^2]
}
$$

令

$$
\mu=\mathbb E[X]
$$

则

$$
\operatorname{Var}(X)
=
\mathbb E[(X-\mu)^2]
$$

### 5.3 方差公式的完整推导

首先展开平方项，

$$
(X-\mu)^2
=
X^2-2\mu X+\mu^2
$$

代入期望，

$$
\operatorname{Var}(X)
=
\mathbb E[X^2-2\mu X+\mu^2]
$$

利用期望的线性性质，

$$
=
\mathbb E[X^2]
-
2\mu\mathbb E[X]
+
\mathbb E[\mu^2]
$$

由于 $\mu$ 为常数，

$$
\mathbb E[\mu^2]=\mu^2
$$

又因为

$$
\mathbb E[X]=\mu
$$

所以

$$
\operatorname{Var}(X)
=
\mathbb E[X^2]-2\mu^2+\mu^2
$$

最终得到

$$
\boxed{
\operatorname{Var}(X)
=
\mathbb E[X^2]-(\mathbb E[X])^2
}
$$

或者

$$
\boxed{
\sigma^2=\mathbb E[X^2]-\mu^2
}
$$

移项得到

$$
\boxed{
\mathbb E[X^2]=\sigma^2+\mu^2
}
$$

这里一定要注意，

$$
\mathbb E[X^2]
$$

与

$$
(\mathbb E[X])^2
$$

具有完全不同的数学含义。

前者是先平方再求期望，后者是先求期望再平方。

二者之间相差一个方差。

### 5.4 零均值高斯误差的二阶矩

假设

$$
\varepsilon\sim\mathcal N(0,s^2)
$$

已知

$$
\mathbb E[\varepsilon]=0
$$

根据方差定义，

$$
\operatorname{Var}(\varepsilon)
=
\mathbb E[\varepsilon^2]
-
(\mathbb E[\varepsilon])^2
$$

因此，

$$
s^2=
\mathbb E[\varepsilon^2]-0
$$

得到

$$
\boxed{
\mathbb E[\varepsilon^2]=s^2
}
$$

这也是大地电磁观测误差中经常出现的一条公式。

---

## 六、从一维推广到二维随机变量

现在考虑两个随机变量，

$$
X_1,\quad X_2
$$

例如，

- $X_1$ 表示地下第一层的电阻率。
- $X_2$ 表示地下第二层的电阻率。

它们具有联合概率密度函数

$$
p(x_1,x_2)
$$

满足

$$
\int_{-\infty}^{+\infty}
\int_{-\infty}^{+\infty}
p(x_1,x_2)
\,\mathrm dx_1\,\mathrm dx_2=1
$$

### 6.1 二维情况下的数学期望

第一个随机变量的期望为

$$
\boxed{
\mathbb E[X_1]
=
\int\int
x_1p(x_1,x_2)
\,\mathrm dx_1\,\mathrm dx_2
}
$$

第二个随机变量的期望为

$$
\boxed{
\mathbb E[X_2]
=
\int\int
x_2p(x_1,x_2)
\,\mathrm dx_1\,\mathrm dx_2
}
$$

令

$$
\mu_1=\mathbb E[X_1]
$$

$$
\mu_2=\mathbb E[X_2]
$$

于是可以构造一个随机向量，

$$
\mathbf X=
\begin{bmatrix}
X_1\\
X_2
\end{bmatrix}
$$

随机向量的期望为

$$
\begin{aligned}
\mathbb E[\mathbf X]
&=
\mathbb E
\left[
\begin{bmatrix}
X_1\\
X_2
\end{bmatrix}
\right]\\
&=
\begin{bmatrix}
\mathbb E[X_1]\\
\mathbb E[X_2]
\end{bmatrix}\\
&=
\begin{bmatrix}
\mu_1\\
\mu_2
\end{bmatrix}
\end{aligned}
$$

最终得到

$$
\boxed{
\mathbb E[\mathbf X]=\boldsymbol\mu
}
$$

其中

$$
\boldsymbol\mu=
\begin{bmatrix}
\mu_1\\
\mu_2
\end{bmatrix}
$$

称为均值向量。

这就是从标量期望推广到向量期望的第一步。

---

## 七、两个随机变量的协方差

一维随机变量可以通过方差描述自身的变化程度。

当有两个随机变量时，我们还需要描述它们之间是否存在共同变化。

例如地下两层电阻率可能存在以下关系：

- 第一层电阻率升高时，第二层也倾向于升高。
- 第一层电阻率升高时，第二层倾向于降低。
- 两层电阻率没有明显的线性相关关系。

为了描述这种共同变化，引入协方差（Covariance）。

### 7.1 协方差的定义

$$
\boxed{
\operatorname{Cov}(X_1,X_2)
=
\mathbb E[
(X_1-\mu_1)(X_2-\mu_2)
]
}
$$

展开括号，

$$
\begin{aligned}
&(X_1-\mu_1)(X_2-\mu_2)\\
={}&X_1X_2-X_1\mu_2-\mu_1X_2+\mu_1\mu_2
\end{aligned}
$$

两边取期望，

$$
\begin{aligned}
\operatorname{Cov}(X_1,X_2)
={}&
\mathbb E[X_1X_2]\\
&-\mu_2\mathbb E[X_1]\\
&-\mu_1\mathbb E[X_2]\\
&+\mu_1\mu_2
\end{aligned}
$$

由于

$$
\mathbb E[X_1]=\mu_1
$$

$$
\mathbb E[X_2]=\mu_2
$$

所以

$$
\begin{aligned}
\operatorname{Cov}(X_1,X_2)
={}&
\mathbb E[X_1X_2]\\
&-\mu_1\mu_2-\mu_1\mu_2+\mu_1\mu_2
\end{aligned}
$$

最终得到

$$
\boxed{
\operatorname{Cov}(X_1,X_2)
=
\mathbb E[X_1X_2]
-
\mathbb E[X_1]\mathbb E[X_2]
}
$$

这与前面一维方差的公式具有相同的结构。

实际上，

$$
\boxed{
\operatorname{Var}(X)
=
\operatorname{Cov}(X,X)
}
$$

方差就是随机变量与其自身的协方差。

### 7.2 协方差的物理意义

| 协方差 | 含义 |
|---|---|
| $\operatorname{Cov}(X_1,X_2)>0$ | 两个变量倾向于同方向变化 |
| $\operatorname{Cov}(X_1,X_2)<0$ | 两个变量倾向于反方向变化 |
| $\operatorname{Cov}(X_1,X_2)=0$ | 两个变量不具有线性相关性 |

进一步可以构造相关系数，

$$
\boxed{
r_{12}
=
\frac{
\operatorname{Cov}(X_1,X_2)
}{
\sigma_1\sigma_2
}
}
$$

其中 $\sigma_1,\sigma_2$ 分别为两个随机变量的标准差，且均大于零。

满足

$$
-1\leq r_{12}\leq1
$$

需要注意，协方差为零一般不能推出两个随机变量相互独立。对于联合高斯分布，这一推论才成立。

---

## 八、从向量期望推导协方差矩阵

**这一节是整篇内容的核心，也是理解贝叶斯大地电磁反演中 $\mathbf C_d$ 和 $\mathbf C_m$ 的基础。**

### 8.1 二维随机向量

定义

$$
\mathbf X=
\begin{bmatrix}
X_1\\
X_2
\end{bmatrix}
$$

其期望为

$$
\boldsymbol\mu=
\begin{bmatrix}
\mu_1\\
\mu_2
\end{bmatrix}
$$

对随机向量进行去均值操作，

$$
\mathbf X-\boldsymbol\mu
=
\begin{bmatrix}
X_1-\mu_1\\
X_2-\mu_2
\end{bmatrix}
$$

其转置为

$$
(\mathbf X-\boldsymbol\mu)^T
=
\begin{bmatrix}
X_1-\mu_1&
X_2-\mu_2
\end{bmatrix}
$$

现在将两者相乘。

注意矩阵乘法的维度，

$$
(2\times1)(1\times2)
=
2\times2
$$

因此，

$$
\begin{aligned}
&(\mathbf X-\boldsymbol\mu)
(\mathbf X-\boldsymbol\mu)^T\\
={}&
\begin{bmatrix}
X_1-\mu_1\\
X_2-\mu_2
\end{bmatrix}
\begin{bmatrix}
X_1-\mu_1&
X_2-\mu_2
\end{bmatrix}
\end{aligned}
$$

展开矩阵乘法得到

$$
=
\begin{bmatrix}
(X_1-\mu_1)^2&
(X_1-\mu_1)(X_2-\mu_2)\\
(X_2-\mu_2)(X_1-\mu_1)&
(X_2-\mu_2)^2
\end{bmatrix}
$$

现在对整个矩阵求期望，

$$
\boxed{
\mathbf C_X
=
\mathbb E[
(\mathbf X-\boldsymbol\mu)
(\mathbf X-\boldsymbol\mu)^T
]
}
$$

由于矩阵的期望就是对矩阵中每个元素分别求期望，因此

$$
\mathbf C_X=
\begin{bmatrix}
\mathbb E[(X_1-\mu_1)^2]&
\mathbb E[(X_1-\mu_1)(X_2-\mu_2)]\\
\mathbb E[(X_2-\mu_2)(X_1-\mu_1)]&
\mathbb E[(X_2-\mu_2)^2]
\end{bmatrix}
$$

根据方差和协方差的定义，

$$
\boxed{
\mathbf C_X=
\begin{bmatrix}
\operatorname{Var}(X_1)&
\operatorname{Cov}(X_1,X_2)\\
\operatorname{Cov}(X_2,X_1)&
\operatorname{Var}(X_2)
\end{bmatrix}
}
$$

也可以写为

$$
\boxed{
\mathbf C_X=
\begin{bmatrix}
\sigma_1^2&\sigma_{12}\\
\sigma_{21}&\sigma_2^2
\end{bmatrix}
}
$$

其中

$$
\sigma_{12}=\sigma_{21}
=
\operatorname{Cov}(X_1,X_2)
$$

因此，实随机向量的协方差矩阵一定是对称矩阵。

### 8.2 为什么要乘以转置？

这是初次接触矩阵概率论时经常遇到的一个问题。

一维情况下，

$$
\operatorname{Var}(X)
=
\mathbb E[(X-\mu)^2]
$$

向量情况下，一个列向量无法直接与同样维度的列向量进行普通矩阵乘法。

有两种可能的运算方式。

#### 第一种：内积

$$
(\mathbf X-\boldsymbol\mu)^T
(\mathbf X-\boldsymbol\mu)
$$

矩阵维度为

$$
(1\times2)(2\times1)=1\times1
$$

结果为

$$
(X_1-\mu_1)^2+(X_2-\mu_2)^2
$$

取期望后得到

$$
\sigma_1^2+\sigma_2^2
$$

这是一个标量，只保留了总方差。

#### 第二种：外积

$$
(\mathbf X-\boldsymbol\mu)
(\mathbf X-\boldsymbol\mu)^T
$$

矩阵维度为

$$
(2\times1)(1\times2)=2\times2
$$

得到

$$
\begin{bmatrix}
(X_1-\mu_1)^2&
(X_1-\mu_1)(X_2-\mu_2)\\
(X_2-\mu_2)(X_1-\mu_1)&
(X_2-\mu_2)^2
\end{bmatrix}
$$

它同时保留了每个变量自身的波动，以及不同变量之间的共同变化。

因此，构造协方差矩阵需要使用外积。

| 运算方式 | 结果维度 | 数学意义 |
|---|---|---|
| $\mathbf x^T\mathbf x$ | $1\times1$ | 向量平方长度 |
| $\mathbf x\mathbf x^T$ | $N\times N$ | 分量之间的两两乘积 |
| $\mathbb E[\mathbf x^T\mathbf x]$ | 标量 | 总二阶矩 |
| $\mathbb E[\mathbf x\mathbf x^T]$ | 矩阵 | 二阶原点矩矩阵 |

---

## 九、推广到任意 $N$ 维随机向量

假设有一个 $N$ 维随机列向量，

$$
\mathbf X=
\begin{bmatrix}
X_1\\
X_2\\
\vdots\\
X_N
\end{bmatrix}
\in\mathbb R^{N\times1}
$$

### 9.1 均值向量

$$
\boxed{
\boldsymbol\mu
=
\mathbb E[\mathbf X]
=
\begin{bmatrix}
\mathbb E[X_1]\\
\mathbb E[X_2]\\
\vdots\\
\mathbb E[X_N]
\end{bmatrix}
}
$$

对于具有联合概率密度的连续随机向量，

$$
\boxed{
\boldsymbol\mu
=
\int_{\mathbb R^N}
\mathbf x\,p(\mathbf x)
\,\mathrm d\mathbf x
}
$$

其中

$$
\mathrm d\mathbf x
=
\mathrm dx_1\mathrm dx_2\cdots\mathrm dx_N
$$

表示 $N$ 维积分的体积元。

### 9.2 二阶原点矩矩阵

首先计算

$$
\mathbf X\mathbf X^T
=
\begin{bmatrix}
X_1\\
X_2\\
\vdots\\
X_N
\end{bmatrix}
\begin{bmatrix}
X_1&X_2&\cdots&X_N
\end{bmatrix}
$$

得到

$$
\mathbf X\mathbf X^T
=
\begin{bmatrix}
X_1^2&X_1X_2&\cdots&X_1X_N\\
X_2X_1&X_2^2&\cdots&X_2X_N\\
\vdots&\vdots&\ddots&\vdots\\
X_NX_1&X_NX_2&\cdots&X_N^2
\end{bmatrix}
$$

两边取期望，

$$
\boxed{
\mathbb E[\mathbf X\mathbf X^T]
=
\begin{bmatrix}
\mathbb E[X_1^2]&\mathbb E[X_1X_2]&\cdots&\mathbb E[X_1X_N]\\
\mathbb E[X_2X_1]&\mathbb E[X_2^2]&\cdots&\mathbb E[X_2X_N]\\
\vdots&\vdots&\ddots&\vdots\\
\mathbb E[X_NX_1]&\mathbb E[X_NX_2]&\cdots&\mathbb E[X_N^2]
\end{bmatrix}
}
$$

### 9.3 协方差矩阵

定义

$$
\mathbf C_X=
\mathbb E[
(\mathbf X-\boldsymbol\mu)
(\mathbf X-\boldsymbol\mu)^T
]
$$

展开得到

$$
\boxed{
\mathbf C_X=
\begin{bmatrix}
\sigma_1^2&\sigma_{12}&\cdots&\sigma_{1N}\\
\sigma_{21}&\sigma_2^2&\cdots&\sigma_{2N}\\
\vdots&\vdots&\ddots&\vdots\\
\sigma_{N1}&\sigma_{N2}&\cdots&\sigma_N^2
\end{bmatrix}
}
$$

其中第 $i$ 行、第 $j$ 列元素为

$$
\boxed{
(\mathbf C_X)_{ij}
=
\mathbb E[(X_i-\mu_i)(X_j-\mu_j)]
}
$$

当 $i=j$ 时，

$$
(\mathbf C_X)_{ii}
=
\operatorname{Var}(X_i)
$$

当 $i\neq j$ 时，

$$
(\mathbf C_X)_{ij}
=
\operatorname{Cov}(X_i,X_j)
$$

因此，协方差矩阵的对角线元素表示方差，非对角线元素表示协方差。

---

## 十、协方差矩阵计算公式的严格推导

前面我们推导过一维方差公式，

$$
\operatorname{Var}(X)
=
\mathbb E[X^2]-(\mathbb E[X])^2
$$

现在将它推广到矩阵形式。

从定义出发，

$$
\mathbf C_X=
\mathbb E[
(\mathbf X-\boldsymbol\mu)
(\mathbf X-\boldsymbol\mu)^T
]
$$

首先对转置进行展开，

$$
=
\mathbb E[
(\mathbf X-\boldsymbol\mu)
(\mathbf X^T-\boldsymbol\mu^T)
]
$$

然后展开矩阵乘法，

$$
\begin{aligned}
\mathbf C_X
=
\mathbb E[
&\mathbf X\mathbf X^T
-\mathbf X\boldsymbol\mu^T\\
&-\boldsymbol\mu\mathbf X^T
+\boldsymbol\mu\boldsymbol\mu^T
]
\end{aligned}
$$

利用期望的线性性质，

$$
\begin{aligned}
\mathbf C_X
={}&
\mathbb E[\mathbf X\mathbf X^T]\\
&-
\mathbb E[\mathbf X\boldsymbol\mu^T]\\
&-
\mathbb E[\boldsymbol\mu\mathbf X^T]\\
&+
\mathbb E[\boldsymbol\mu\boldsymbol\mu^T]
\end{aligned}
$$

由于 $\boldsymbol\mu$ 为确定的均值向量，因此可以移出期望算子。

$$
\begin{aligned}
\mathbf C_X
={}&
\mathbb E[\mathbf X\mathbf X^T]\\
&-
\mathbb E[\mathbf X]\boldsymbol\mu^T\\
&-
\boldsymbol\mu\mathbb E[\mathbf X^T]\\
&+
\boldsymbol\mu\boldsymbol\mu^T
\end{aligned}
$$

又由于

$$
\mathbb E[\mathbf X]
=\boldsymbol\mu
$$

$$
\mathbb E[\mathbf X^T]
=
\mathbb E[\mathbf X]^T
=
\boldsymbol\mu^T
$$

所以

$$
\begin{aligned}
\mathbf C_X
={}&
\mathbb E[\mathbf X\mathbf X^T]\\
&-\boldsymbol\mu\boldsymbol\mu^T\\
&-\boldsymbol\mu\boldsymbol\mu^T\\
&+\boldsymbol\mu\boldsymbol\mu^T
\end{aligned}
$$

最终得到

$$
\boxed{
\mathbf C_X=
\mathbb E[\mathbf X\mathbf X^T]
-
\boldsymbol\mu\boldsymbol\mu^T
}
$$

即

$$
\boxed{
\mathbf C_X=
\mathbb E[\mathbf X\mathbf X^T]
-
\mathbb E[\mathbf X]
\mathbb E[\mathbf X]^T
}
$$

整理后还可以得到

$$
\boxed{
\mathbb E[\mathbf X\mathbf X^T]
=
\mathbf C_X+
\boldsymbol\mu\boldsymbol\mu^T
}
$$

当随机向量均值为零时，

$$
\boldsymbol\mu=\mathbf0
$$

则

$$
\boxed{
\mathbf C_X=
\mathbb E[\mathbf X\mathbf X^T]
}
$$

这就是为什么在许多贝叶斯反演论文中，零均值观测误差的协方差矩阵直接写成

$$
\boxed{
\mathbf C_d=
\mathbb E[\boldsymbol\varepsilon
\boldsymbol\varepsilon^T]
}
$$

---

## 十一、通过具体数值手算一个协方差矩阵

下面通过一个大地电磁反演的数值例子，把上述所有公式串联起来。

假设进行一个两层地下电阻率模型的反演，获得四个等权后验样本。

| 样本 | 第一层电阻率 $\rho_1$ | 第二层电阻率 $\rho_2$ |
|---|---:|---:|
| 1 | 80 | 40 |
| 2 | 90 | 60 |
| 3 | 110 | 50 |
| 4 | 120 | 70 |

单位均为 $\Omega\cdot\mathrm m$。

将每个模型样本写成列向量，

$$
\mathbf m^{(1)}
=
\begin{bmatrix}
80\\40
\end{bmatrix}
$$

$$
\mathbf m^{(2)}
=
\begin{bmatrix}
90\\60
\end{bmatrix}
$$

$$
\mathbf m^{(3)}
=
\begin{bmatrix}
110\\50
\end{bmatrix}
$$

$$
\mathbf m^{(4)}
=
\begin{bmatrix}
120\\70
\end{bmatrix}
$$

这里直接使用物理电阻率作为模型参数，便于手算。

### 11.1 第一步，计算均值向量

$$
\boldsymbol\mu
=
\frac14
\sum_{l=1}^{4}\mathbf m^{(l)}
$$

其中 $l$ 为样本编号。

代入，

$$
\boldsymbol\mu
=
\frac14
\left(
\begin{bmatrix}80\\40\end{bmatrix}
+
\begin{bmatrix}90\\60\end{bmatrix}
+
\begin{bmatrix}110\\50\end{bmatrix}
+
\begin{bmatrix}120\\70\end{bmatrix}
\right)
$$

得到

$$
=
\frac14
\begin{bmatrix}
400\\220
\end{bmatrix}
$$

因此

$$
\boxed{
\boldsymbol\mu=
\begin{bmatrix}
100\\55
\end{bmatrix}
}
$$

### 11.2 第二步，去除均值

定义

$$
\Delta\mathbf m^{(l)}
=
\mathbf m^{(l)}-\boldsymbol\mu
$$

则

$$
\Delta\mathbf m^{(1)}
=
\begin{bmatrix}
-20\\-15
\end{bmatrix}
$$

$$
\Delta\mathbf m^{(2)}
=
\begin{bmatrix}
-10\\5
\end{bmatrix}
$$

$$
\Delta\mathbf m^{(3)}
=
\begin{bmatrix}
10\\-5
\end{bmatrix}
$$

$$
\Delta\mathbf m^{(4)}
=
\begin{bmatrix}
20\\15
\end{bmatrix}
$$

### 11.3 第三步，计算每个样本的外积

第一个样本，

$$
\begin{aligned}
\Delta\mathbf m^{(1)}
(\Delta\mathbf m^{(1)})^T
&=
\begin{bmatrix}
-20\\-15
\end{bmatrix}
\begin{bmatrix}
-20&-15
\end{bmatrix}\\
&=
\begin{bmatrix}
400&300\\
300&225
\end{bmatrix}
\end{aligned}
$$

第二个样本，

$$
\begin{aligned}
\Delta\mathbf m^{(2)}
(\Delta\mathbf m^{(2)})^T
&=
\begin{bmatrix}
-10\\5
\end{bmatrix}
\begin{bmatrix}
-10&5
\end{bmatrix}\\
&=
\begin{bmatrix}
100&-50\\
-50&25
\end{bmatrix}
\end{aligned}
$$

第三个样本，

$$
\Delta\mathbf m^{(3)}
(\Delta\mathbf m^{(3)})^T
=
\begin{bmatrix}
100&-50\\
-50&25
\end{bmatrix}
$$

第四个样本，

$$
\Delta\mathbf m^{(4)}
(\Delta\mathbf m^{(4)})^T
=
\begin{bmatrix}
400&300\\
300&225
\end{bmatrix}
$$

### 11.4 第四步，对矩阵求平均

将四个样本视为等概率离散分布，协方差矩阵为

$$
\mathbf C_m=
\frac14
\sum_{l=1}^{4}
\Delta\mathbf m^{(l)}
(\Delta\mathbf m^{(l)})^T
$$

代入，

$$
\begin{aligned}
\mathbf C_m
=\frac14\Bigg(
&\begin{bmatrix}
400&300\\300&225
\end{bmatrix}
+
\begin{bmatrix}
100&-50\\-50&25
\end{bmatrix}\\
+{}&
\begin{bmatrix}
100&-50\\-50&25
\end{bmatrix}
+
\begin{bmatrix}
400&300\\300&225
\end{bmatrix}
\Bigg)
\end{aligned}
$$

得到

$$
\mathbf C_m=
\frac14
\begin{bmatrix}
1000&500\\
500&500
\end{bmatrix}
$$

最终得到

$$
\boxed{
\mathbf C_m=
\begin{bmatrix}
250&125\\
125&125
\end{bmatrix}
}
$$

单位为 $(\Omega\cdot\mathrm m)^2$。

### 11.5 如何解释计算结果？

第一层电阻率方差，

$$
\sigma_1^2=250
$$

第一层电阻率标准差，

$$
\sigma_1=\sqrt{250}=15.81
$$

第二层电阻率方差，

$$
\sigma_2^2=125
$$

第二层电阻率标准差，

$$
\sigma_2=\sqrt{125}=11.18
$$

两层电阻率的协方差，

$$
\operatorname{Cov}(\rho_1,\rho_2)=125
$$

相关系数为

$$
\begin{aligned}
r_{12}
&=
\frac{125}{\sqrt{250}\sqrt{125}}\\
&=0.7071
\end{aligned}
$$

因此结果可以总结为

| 统计量 | 第一层 | 第二层 |
|---|---:|---:|
| 平均电阻率 | 100 | 55 |
| 方差 | 250 | 125 |
| 标准差 | 15.81 | 11.18 |
| 两层相关系数 | \multicolumn{}{}{} $0.7071$ | $0.7071$ |

这意味着在这四个样本中，两个地层的电阻率具有正相关关系。

需要注意，这里使用 $1/4$ 是在计算四个等权样本构成的经验分布的协方差。如果利用独立样本估计未知总体协方差，常用无偏估计的分母为 $4-1=3$。

---

## 十二、如何直接利用矩阵计算均值和协方差？

实际进行贝叶斯反演时，可能会产生10000个甚至更多的模型样本。

逐个计算外积效率较低，可以直接采用矩阵运算。

### 12.1 构建样本矩阵

仍然使用上面的例子，将每个模型样本作为一行。

$$
\mathbf M=
\begin{bmatrix}
80&40\\
90&60\\
110&50\\
120&70
\end{bmatrix}
$$

矩阵维度为

$$
\mathbf M\in\mathbb R^{4\times2}
$$

其中，

- 行数表示样本数量。
- 列数表示模型参数数量。

### 12.2 计算均值向量

定义全1列向量，

$$
\mathbf1=
\begin{bmatrix}
1\\1\\1\\1
\end{bmatrix}
$$

则

$$
\boldsymbol\mu
=
\frac14\mathbf M^T\mathbf1
$$

代入，

$$
=
\frac14
\begin{bmatrix}
80&90&110&120\\
40&60&50&70
\end{bmatrix}
\begin{bmatrix}
1\\1\\1\\1
\end{bmatrix}
$$

得到

$$
\boxed{
\boldsymbol\mu=
\begin{bmatrix}
100\\55
\end{bmatrix}
}
$$

### 12.3 构建中心化矩阵

定义

$$
\mathbf M_c=
\mathbf M-\mathbf1\boldsymbol\mu^T
$$

其中下标 $c$ 表示中心化。

展开得到

$$
\mathbf M_c=
\begin{bmatrix}
80&40\\
90&60\\
110&50\\
120&70
\end{bmatrix}
-
\begin{bmatrix}
100&55\\
100&55\\
100&55\\
100&55
\end{bmatrix}
$$

因此

$$
\boxed{
\mathbf M_c=
\begin{bmatrix}
-20&-15\\
-10&5\\
10&-5\\
20&15
\end{bmatrix}
}
$$

### 12.4 矩阵乘法计算协方差

直接计算

$$
\boxed{
\mathbf C_m=
\frac14\mathbf M_c^T\mathbf M_c
}
$$

代入得到

$$
\mathbf C_m=
\frac14
\begin{bmatrix}
-20&-10&10&20\\
-15&5&-5&15
\end{bmatrix}
\begin{bmatrix}
-20&-15\\
-10&5\\
10&-5\\
20&15
\end{bmatrix}
$$

计算第一个元素，

$$
C_{11}
=
\frac14
[
(-20)^2+(-10)^2+10^2+20^2
]
=250
$$

计算第二个元素，

$$
\begin{aligned}
C_{12}
=\frac14[
&(-20)(-15)+(-10)(5)\\
&+(10)(-5)+(20)(15)]
\end{aligned}
$$

$$
=125
$$

最终得到

$$
\boxed{
\mathbf C_m=
\begin{bmatrix}
250&125\\
125&125
\end{bmatrix}
}
$$

这与前面逐个样本计算外积的结果完全相同。

### 12.5 推广到任意数量样本

假设有 $L$ 个后验模型样本，每个模型包含 $M$ 个参数。

则

$$
\mathbf M\in\mathbb R^{L\times M}
$$

均值向量为

$$
\boxed{
\boldsymbol\mu=
\frac1L\mathbf M^T\mathbf1_L
}
$$

中心化矩阵为

$$
\boxed{
\mathbf M_c=
\mathbf M-\mathbf1_L\boldsymbol\mu^T
}
$$

经验分布协方差矩阵为

$$
\boxed{
\mathbf C_m=
\frac1L\mathbf M_c^T\mathbf M_c
}
$$

对于独立同分布样本，常用无偏样本协方差估计为

$$
\boxed{
\widehat{\mathbf C}_m=
\frac1{L-1}\mathbf M_c^T\mathbf M_c
}
$$

其中 $\mathbf1_L$ 为长度为 $L$ 的全1列向量。

对于 MCMC 样本，样本之间通常存在自相关，因此还需要考虑有效样本量，不能仅凭样本总数判断估计精度。

---

## 十三、随机矩阵的数学期望

前面讨论的是随机向量。现在进一步推广到随机矩阵。

假设

$$
\mathbf X=
\begin{bmatrix}
X_{11}&X_{12}\\
X_{21}&X_{22}
\end{bmatrix}
$$

矩阵中的每个元素都是随机变量。

那么矩阵的数学期望定义为

$$
\boxed{
\mathbb E[\mathbf X]
=
\begin{bmatrix}
\mathbb E[X_{11}]&\mathbb E[X_{12}]\\
\mathbb E[X_{21}]&\mathbb E[X_{22}]
\end{bmatrix}
}
$$

推广到一般形式，

$$
\mathbf X\in\mathbb R^{m\times n}
$$

则

$$
\boxed{
(\mathbb E[\mathbf X])_{ij}
=
\mathbb E[X_{ij}]
}
$$

因此，矩阵的期望可以直接理解为对每一个位置的随机变量分别取期望。

例如，对于二维大地电磁反演，每个后验样本均为一个 $64\times64$ 电阻率矩阵。

$$
\mathbf R^{(1)},\mathbf R^{(2)},\cdots,\mathbf R^{(L)}
$$

则其后验平均电阻率模型可以估计为

$$
\boxed{
\overline{\mathbf R}
=
\frac1L\sum_{l=1}^{L}\mathbf R^{(l)}
}
$$

结果仍然是一个 $64\times64$ 的矩阵。

但是，如果要计算所有网格之间的完整协方差矩阵，需要将每个 $64\times64$ 的模型展开为4096维向量。这时协方差矩阵的维度为

$$
4096\times4096
$$

这一点在二维、三维贝叶斯反演中尤其重要。

---

## 十四、矩阵线性变换的数学期望

下面开始进入贝叶斯线性反演最核心的部分。

假设一个随机向量满足

$$
\boxed{
\mathbf Y=\mathbf A\mathbf X+\mathbf b
}
$$

其中，

| 符号 | 含义 | 维度 |
|---|---|---|
| $\mathbf X$ | 输入随机向量 | $M\times1$ |
| $\mathbf A$ | 确定的线性变换矩阵 | $N\times M$ |
| $\mathbf b$ | 确定的偏移向量 | $N\times1$ |
| $\mathbf Y$ | 输出随机向量 | $N\times1$ |

### 14.1 均值的传播

对两边求期望，

$$
\mathbb E[\mathbf Y]
=
\mathbb E[\mathbf A\mathbf X+\mathbf b]
$$

根据期望线性性质，

$$
=
\mathbb E[\mathbf A\mathbf X]
+
\mathbb E[\mathbf b]
$$

因为 $\mathbf A$ 和 $\mathbf b$ 为确定的矩阵和向量，

$$
=
\mathbf A\mathbb E[\mathbf X]+\mathbf b
$$

因此，

$$
\boxed{
\mathbb E[\mathbf Y]
=
\mathbf A\mathbb E[\mathbf X]+\mathbf b
}
$$

令

$$
\boldsymbol\mu_X=\mathbb E[\mathbf X]
$$

$$
\boldsymbol\mu_Y=\mathbb E[\mathbf Y]
$$

最终得到

$$
\boxed{
\boldsymbol\mu_Y=
\mathbf A\boldsymbol\mu_X+\mathbf b
}
$$

它就是一维公式

$$
\mathbb E[aX+b]=a\mathbb E[X]+b
$$

的矩阵推广。

### 14.2 协方差的传播

从协方差定义出发，

$$
\mathbf C_Y=
\mathbb E[
(\mathbf Y-\boldsymbol\mu_Y)
(\mathbf Y-\boldsymbol\mu_Y)^T
]
$$

已知

$$
\mathbf Y=\mathbf A\mathbf X+\mathbf b
$$

$$
\boldsymbol\mu_Y
=
\mathbf A\boldsymbol\mu_X+\mathbf b
$$

两者相减，

$$
\begin{aligned}
\mathbf Y-\boldsymbol\mu_Y
&=
\mathbf A\mathbf X+\mathbf b
-
(\mathbf A\boldsymbol\mu_X+\mathbf b)\\
&=
\mathbf A(\mathbf X-\boldsymbol\mu_X)
\end{aligned}
$$

代入协方差定义，

$$
\begin{aligned}
\mathbf C_Y=
\mathbb E\Big[
&\mathbf A(\mathbf X-\boldsymbol\mu_X)\\
&\cdot
(\mathbf A(\mathbf X-\boldsymbol\mu_X))^T
\Big]
\end{aligned}
$$

根据矩阵转置性质，

$$
(\mathbf A\mathbf B)^T
=
\mathbf B^T\mathbf A^T
$$

因此，

$$
\begin{aligned}
\mathbf C_Y=
\mathbb E[
&\mathbf A
(\mathbf X-\boldsymbol\mu_X)\\
&\cdot
(\mathbf X-\boldsymbol\mu_X)^T
\mathbf A^T
]
\end{aligned}
$$

由于 $\mathbf A$ 为确定的矩阵，可以移出期望算子，但必须保持原有乘法顺序。

$$
\mathbf C_Y=
\mathbf A
\mathbb E[
(\mathbf X-\boldsymbol\mu_X)
(\mathbf X-\boldsymbol\mu_X)^T
]
\mathbf A^T
$$

根据协方差矩阵定义，

$$
\boxed{
\mathbf C_Y=
\mathbf A\mathbf C_X\mathbf A^T
}
$$

这是一条非常重要的公式，称为线性变换下的协方差传播公式。

它对应的一维公式为

$$
\operatorname{Var}(aX+b)
=
a^2\operatorname{Var}(X)
$$

可以对比理解。

| 一维标量 | 多维矩阵 |
|---|---|
| $Y=aX+b$ | $\mathbf Y=\mathbf A\mathbf X+\mathbf b$ |
| $\mu_Y=a\mu_X+b$ | $\boldsymbol\mu_Y=\mathbf A\boldsymbol\mu_X+\mathbf b$ |
| $\sigma_Y^2=a^2\sigma_X^2$ | $\mathbf C_Y=\mathbf A\mathbf C_X\mathbf A^T$ |

---

## 十五、应用于大地电磁贝叶斯反演

现在我们回到最开始的大地电磁观测方程。

### 15.1 给定地下模型时的观测期望

假设

$$
\mathbf D=\mathbf F(\mathbf m)+\boldsymbol\varepsilon
$$

其中

$$
\boldsymbol\varepsilon
\sim\mathcal N(\mathbf0,\mathbf C_d)
$$

假设噪声独立于模型。

当给定地下模型 $\mathbf m$ 时，

$$
\begin{aligned}
\mathbb E[\mathbf D|\mathbf m]
&=
\mathbb E[
\mathbf F(\mathbf m)+\boldsymbol\varepsilon
|\mathbf m]\\
&=
\mathbf F(\mathbf m)
+
\mathbb E[\boldsymbol\varepsilon|\mathbf m]\\
&=
\mathbf F(\mathbf m)+\mathbf0
\end{aligned}
$$

于是，

$$
\boxed{
\mathbb E[\mathbf D|\mathbf m]
=
\mathbf F(\mathbf m)
}
$$

再计算条件协方差，

$$
\begin{aligned}
\operatorname{Cov}(\mathbf D|\mathbf m)
=
\mathbb E[
&(\mathbf D-\mathbf F(\mathbf m))\\
&(\mathbf D-\mathbf F(\mathbf m))^T
|\mathbf m
]
\end{aligned}
$$

由于

$$
\mathbf D-\mathbf F(\mathbf m)
=
\boldsymbol\varepsilon
$$

因此，

$$
\operatorname{Cov}(\mathbf D|\mathbf m)
=
\mathbb E[
\boldsymbol\varepsilon
\boldsymbol\varepsilon^T
|\mathbf m
]
$$

最终得到

$$
\boxed{
\operatorname{Cov}(\mathbf D|\mathbf m)
=
\mathbf C_d
}
$$

结合高斯噪声假设，

$$
\boxed{
\mathbf D|\mathbf m
\sim
\mathcal N(
\mathbf F(\mathbf m),
\mathbf C_d
)
}
$$

这正好回答了你上一个问题中，如何由误差概率分布得到观测数据的条件概率分布。

### 15.2 地下模型本身也是随机变量时

在贝叶斯反演中，地下模型也可以被建模为随机向量。

为了便于推导，假设正演关系是线性的，

$$
\mathbf D=\mathbf G\mathbf M+\boldsymbol\varepsilon
$$

其中，

$$
\mathbf M\sim
\mathcal N(\mathbf m_0,\mathbf C_m)
$$

$$
\boldsymbol\varepsilon\sim
\mathcal N(\mathbf0,\mathbf C_d)
$$

这里 $\mathbf M$ 表示随机地下模型，$\mathbf m_0$ 为先验模型均值，$\mathbf G$ 为线性正演矩阵。

假设模型与观测误差相互独立。

那么观测数据的期望为

$$
\begin{aligned}
\mathbb E[\mathbf D]
&=
\mathbb E[
\mathbf G\mathbf M+\boldsymbol\varepsilon]\\
&=
\mathbf G\mathbb E[\mathbf M]
+
\mathbb E[\boldsymbol\varepsilon]\\
&=
\mathbf G\mathbf m_0
\end{aligned}
$$

即

$$
\boxed{
\mathbb E[\mathbf D]
=
\mathbf G\mathbf m_0
}
$$

接下来计算协方差。

首先，

$$
\mathbf D-\mathbb E[\mathbf D]
=
\mathbf G(\mathbf M-\mathbf m_0)
+
\boldsymbol\varepsilon
$$

令

$$
\Delta\mathbf M=\mathbf M-\mathbf m_0
$$

则

$$
\begin{aligned}
\operatorname{Cov}(\mathbf D)
=
\mathbb E[
&(\mathbf G\Delta\mathbf M+\boldsymbol\varepsilon)\\
&(\mathbf G\Delta\mathbf M+\boldsymbol\varepsilon)^T
]
\end{aligned}
$$

展开得到

$$
\begin{aligned}
\operatorname{Cov}(\mathbf D)
={}&
\mathbf G
\mathbb E[\Delta\mathbf M\Delta\mathbf M^T]
\mathbf G^T\\
&+
\mathbf G
\mathbb E[\Delta\mathbf M\boldsymbol\varepsilon^T]\\
&+
\mathbb E[\boldsymbol\varepsilon\Delta\mathbf M^T]
\mathbf G^T\\
&+
\mathbb E[\boldsymbol\varepsilon\boldsymbol\varepsilon^T]
\end{aligned}
$$

由于模型和误差相互独立，并且二者的中心化变量均值为零，

$$
\mathbb E[\Delta\mathbf M\boldsymbol\varepsilon^T]
=\mathbf0
$$

$$
\mathbb E[\boldsymbol\varepsilon\Delta\mathbf M^T]
=\mathbf0
$$

因此，

$$
\boxed{
\operatorname{Cov}(\mathbf D)
=
\mathbf G\mathbf C_m\mathbf G^T
+
\mathbf C_d
}
$$

最终得到观测数据的先验预测分布，

$$
\boxed{
\mathbf D
\sim
\mathcal N
\left(
\mathbf G\mathbf m_0,
\mathbf G\mathbf C_m\mathbf G^T+\mathbf C_d
\right)
}
$$

这个公式非常值得记住。

$$
\underbrace{
\operatorname{Cov}(\mathbf D)
}_{\text{观测数据总不确定性}}
=
\underbrace{
\mathbf G\mathbf C_m\mathbf G^T
}_{\text{地下模型不确定性传播}}
+
\underbrace{
\mathbf C_d
}_{\text{观测误差不确定性}}
$$

### 15.3 给定模型和未给定模型的区别

| 对比内容 | 给定地下模型 | 地下模型也是随机变量 |
|---|---|---|
| 数据分布 | $p(\mathbf d\mid\mathbf m)$ | $p(\mathbf d)$ |
| 数据期望 | $\mathbf G\mathbf m$ | $\mathbf G\mathbf m_0$ |
| 数据协方差 | $\mathbf C_d$ | $\mathbf G\mathbf C_m\mathbf G^T+\mathbf C_d$ |
| 贝叶斯含义 | 似然 | 先验预测分布或证据密度 |

这里使用的是线性高斯模型。实际大地电磁正演通常是非线性的，此时一般有

$$
\boxed{
\mathbb E[\mathbf F(\mathbf M)]
\neq
\mathbf F(\mathbb E[\mathbf M])
}
$$

因此不能直接把模型均值代入非线性正演并认为结果就是响应均值。

这也是大地电磁贝叶斯反演中需要蒙特卡洛采样的一个重要原因。

---

## 十六、后验期望如何计算？

这是最终进行贝叶斯反演时需要解决的问题。

通过贝叶斯公式得到后验概率密度，

$$
p(\mathbf m|\mathbf d)
=
\frac{
p(\mathbf d|\mathbf m)p(\mathbf m)
}{
p(\mathbf d)
}
$$

根据随机向量期望的定义，后验平均模型为

$$
\boxed{
\mathbf m_{\mathrm{post}}
=
\mathbb E[\mathbf M|\mathbf d]
=
\int
\mathbf m\,p(\mathbf m|\mathbf d)
\,\mathrm d\mathbf m
}
$$

代入贝叶斯公式，

$$
\mathbf m_{\mathrm{post}}
=
\int
\mathbf m
\frac{
p(\mathbf d|\mathbf m)p(\mathbf m)
}{
p(\mathbf d)
}
\,\mathrm d\mathbf m
$$

由于 $p(\mathbf d)$ 与积分变量无关，

$$
=
\frac1{p(\mathbf d)}
\int
\mathbf m
p(\mathbf d|\mathbf m)p(\mathbf m)
\,\mathrm d\mathbf m
$$

而

$$
p(\mathbf d)
=
\int
p(\mathbf d|\mathbf m)p(\mathbf m)
\,\mathrm d\mathbf m
$$

因此，

$$
\boxed{
\mathbb E[\mathbf M|\mathbf d]
=
\frac{
\displaystyle\int
\mathbf m\,p(\mathbf d|\mathbf m)p(\mathbf m)
\,\mathrm d\mathbf m
}{
\displaystyle\int
p(\mathbf d|\mathbf m)p(\mathbf m)
\,\mathrm d\mathbf m
}
}
$$

对于一个具有4096个模型参数的二维大地电磁问题，这就是4096维积分。

直接计算通常非常困难。

因此，可以采用 MCMC 从后验分布中获得样本，

$$
\mathbf m^{(l)}
\sim p(\mathbf m|\mathbf d)
$$

在采样充分收敛等条件下，利用蒙特卡洛积分估计，

$$
\boxed{
\mathbb E[\mathbf M|\mathbf d]
\approx
\frac1L
\sum_{l=1}^{L}\mathbf m^{(l)}
}
$$

后验协方差矩阵对应为

$$
\boxed{
\begin{aligned}
\mathbf C_{\mathrm{post}}
=\int&
(\mathbf m-\mathbf m_{\mathrm{post}})\\
&\cdot
(\mathbf m-\mathbf m_{\mathrm{post}})^T\\
&\cdot p(\mathbf m|\mathbf d)
\,\mathrm d\mathbf m
\end{aligned}
}
$$

采用样本近似，

$$
\boxed{
\widehat{\mathbf C}_{\mathrm{post}}
=
\frac1L\sum_{l=1}^{L}
(\mathbf m^{(l)}-\bar{\mathbf m})
(\mathbf m^{(l)}-\bar{\mathbf m})^T
}
$$

其中

$$
\bar{\mathbf m}
=
\frac1L\sum_{l=1}^{L}\mathbf m^{(l)}
$$

所以，MCMC 一个非常重要的作用，就是将难以直接计算的高维概率积分转化为样本平均和矩阵运算。

---

## 十七、使用 Python 实现上述期望和矩阵计算

下面的代码使用前面四个两层电阻率模型样本，可以直接运行。

```python
import numpy as np

## ==========================================
## 1. 构建后验模型样本
## ==========================================

## 每一行是一个地下模型
## 每一列对应一个地层的电阻率

M = np.array([
    [80,  40],
    [90,  60],
    [110, 50],
    [120, 70]
], dtype=float)

## 样本数量和模型参数数量
L, n_parameters = M.shape

print("样本数量：", L)
print("模型参数数量：", n_parameters)


## ==========================================
## 2. 计算数学期望，即均值向量
## ==========================================

mu = np.mean(M, axis=0)

print("均值向量：")
print(mu)


## ==========================================
## 3. 对模型样本进行中心化
## ==========================================

M_centered = M - mu

print("中心化矩阵：")
print(M_centered)


## ==========================================
## 4. 计算经验分布协方差矩阵
## ==========================================

C = M_centered.T @ M_centered / L

print("协方差矩阵：")
print(C)


## ==========================================
## 5. 利用 NumPy 内置函数验证
## ==========================================

C_numpy = np.cov(
    M,
    rowvar=False,
    ddof=0
)

print("NumPy计算的协方差矩阵：")
print(C_numpy)

assert np.allclose(C, C_numpy)


## ==========================================
## 6. 计算方差
## ==========================================

variance = np.diag(C)

print("各地层电阻率方差：")
print(variance)


## ==========================================
## 7. 计算标准差
## ==========================================

std = np.sqrt(variance)

print("各地层电阻率标准差：")
print(std)


## ==========================================
## 8. 计算相关系数矩阵
## ==========================================

correlation = C / np.outer(std, std)

print("相关系数矩阵：")
print(correlation)


## ==========================================
## 9. 验证二阶矩公式
## ==========================================

## E[XX^T]

second_moment = M.T @ M / L

## E[X]E[X]^T

mean_outer = np.outer(mu, mu)

## C = E[XX^T] - E[X]E[X]^T

C_verify = second_moment - mean_outer

print("利用二阶矩计算的协方差矩阵：")
print(C_verify)

assert np.allclose(C, C_verify)
```

根据上述手算，预期输出为

```text
样本数量：4

模型参数数量：2

均值向量：
[100.  55.]

中心化矩阵：
[[-20. -15.]
 [-10.   5.]
 [ 10.  -5.]
 [ 20.  15.]]

协方差矩阵：
[[250. 125.]
 [125. 125.]]

各地层电阻率方差：
[250. 125.]

各地层电阻率标准差：
[15.8113883  11.18033989]

相关系数矩阵：
[[1.         0.70710678]
 [0.70710678 1.        ]]
```

### 对于二维大地电磁反演

假设你的深度学习网络或者 MCMC 已经生成1000个二维电阻率模型，每个模型大小为 $64\times64$。

```python
## posterior_models.shape = (1000, 64, 64)

## 后验平均电阻率模型
mean_model = np.mean(
    posterior_models,
    axis=0
)

## 后验方差模型
variance_model = np.var(
    posterior_models,
    axis=0
)

## 后验标准差模型
std_model = np.std(
    posterior_models,
    axis=0
)

## 后验中位数模型
median_model = np.median(
    posterior_models,
    axis=0
)

## 95%点态可信区间下限
lower_model = np.percentile(
    posterior_models,
    2.5,
    axis=0
)

## 95%点态可信区间上限
upper_model = np.percentile(
    posterior_models,
    97.5,
    axis=0
)

## 电阻率低于10 Ω·m的后验概率
low_resistivity_probability = np.mean(
    posterior_models < 10,
    axis=0
)
```

假设这里的 `posterior_models` 已经是物理电阻率，计算结果的维度如下。

| 结果 | 数组维度 | 物理含义 |
|---|---|---|
| `posterior_models` | (1000,64,64) | 全部后验模型 |
| `mean_model` | (64,64) | 平均电阻率模型 |
| `variance_model` | (64,64) | 方差剖面 |
| `std_model` | (64,64) | 不确定性剖面 |
| `median_model` | (64,64) | 后验中位数剖面 |
| `lower_model` | (64,64) | 95%可信区间下限 |
| `upper_model` | (64,64) | 95%可信区间上限 |
| `low_resistivity_probability` | (64,64) | 低阻体出现概率 |

如果需要计算完整的模型协方差矩阵，

```python
## 将二维模型展开为向量
M = posterior_models.reshape(1000, -1)

## M.shape = (1000, 4096)

## 计算均值
mu = np.mean(M, axis=0)

## 中心化
M_centered = M - mu

## 计算完整协方差矩阵
C_post = M_centered.T @ M_centered / 1000

print(C_post.shape)
```

结果为

```text
(4096, 4096)
```

需要注意，1000个中心化样本形成的协方差矩阵秩最多为999，因此这个4096维的经验协方差矩阵一定是奇异的，不能直接求逆。

---

## 十八、最后总结：从一维到矩阵的完整数学对应关系

建议你将下面这张表保存下来，今后阅读贝叶斯反演论文时会经常用到。

| 数学概念 | 一维标量形式 | 多维向量及矩阵形式 |
|---|---|---|
| 随机变量 | $X$ | $\mathbf X$ |
| 数学期望 | $\mu=\mathbb E[X]$ | $\boldsymbol\mu=\mathbb E[\mathbf X]$ |
| 期望积分 | $\int xp(x)\mathrm dx$ | $\int\mathbf x p(\mathbf x)\mathrm d\mathbf x$ |
| 去均值 | $X-\mu$ | $\mathbf X-\boldsymbol\mu$ |
| 二阶矩 | $\mathbb E[X^2]$ | $\mathbb E[\mathbf X\mathbf X^T]$ |
| 方差或协方差 | $\mathbb E[(X-\mu)^2]$ | $\mathbb E[(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^T]$ |
| 方差计算 | $\mathbb E[X^2]-\mu^2$ | $\mathbb E[\mathbf X\mathbf X^T]-\boldsymbol\mu\boldsymbol\mu^T$ |
| 零均值方差 | $\mathbb E[X^2]$ | $\mathbb E[\mathbf X\mathbf X^T]$ |
| 线性变换 | $Y=aX+b$ | $\mathbf Y=\mathbf A\mathbf X+\mathbf b$ |
| 均值传播 | $a\mu+b$ | $\mathbf A\boldsymbol\mu+\mathbf b$ |
| 方差传播 | $a^2\sigma^2$ | $\mathbf A\mathbf C_X\mathbf A^T$ |
| 高斯分布 | $\mathcal N(\mu,\sigma^2)$ | $\mathcal N(\boldsymbol\mu,\mathbf C_X)$ |

---

## 十九、建议你接下来重点掌握的五个公式

如果你想深入研究贝叶斯大地电磁反演，我建议先完全理解下面五个公式。

**第一，随机向量的数学期望。**

$$
\boxed{
\boldsymbol\mu=
\int\mathbf x p(\mathbf x)\,\mathrm d\mathbf x
}
$$

**第二，协方差矩阵的定义。**

$$
\boxed{
\mathbf C_X=
\mathbb E[
(\mathbf X-\boldsymbol\mu)
(\mathbf X-\boldsymbol\mu)^T
]
}
$$

**第三，协方差矩阵与二阶矩的关系。**

$$
\boxed{
\mathbf C_X=
\mathbb E[\mathbf X\mathbf X^T]
-
\mathbb E[\mathbf X]\mathbb E[\mathbf X]^T
}
$$

**第四，协方差传播公式。**

$$
\boxed{
\operatorname{Cov}(\mathbf A\mathbf X+\mathbf b)
=
\mathbf A\mathbf C_X\mathbf A^T
}
$$

**第五，贝叶斯反演中的后验期望。**

$$
\boxed{
\mathbb E[\mathbf M|\mathbf d]
=
\int
\mathbf m\,p(\mathbf m|\mathbf d)
\,\mathrm d\mathbf m
}
$$

这五个公式掌握以后，就可以进一步推导线性高斯贝叶斯反演中非常经典的后验均值公式，

$$
\boxed{
\begin{aligned}
\mathbf m_{\mathrm{post}}
={}&\mathbf m_0\\
&+\mathbf C_m\mathbf G^T
(\mathbf G\mathbf C_m\mathbf G^T+\mathbf C_d)^{-1}\\
&\quad\cdot(\mathbf d-\mathbf G\mathbf m_0)
\end{aligned}
}
$$

以及后验协方差公式，

$$
\boxed{
\begin{aligned}
\mathbf C_{\mathrm{post}}
={}&\mathbf C_m\\
&-\mathbf C_m\mathbf G^T
(\mathbf G\mathbf C_m\mathbf G^T+\mathbf C_d)^{-1}
\mathbf G\mathbf C_m
\end{aligned}
}
$$

这两条公式将数学期望、协方差矩阵、高斯分布、贝叶斯理论和地球物理反演完整地联系在了一起。

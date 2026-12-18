# GPML 第 2 章：高斯过程回归

> 配套的完整逐节学习页（含交互图）在 Muse 的 Space「GPML 第2章中文学习网页」；这里是温习用的骨架笔记。原章：Rasmussen & Williams, *Gaussian Processes for Machine Learning*, Ch. 2 Regression。

## 一条主线

高斯过程回归 = 对函数放先验、用数据更新成后验、预测给出完整分布（均值 + 不确定性）。两种等价视角：权重空间（不确定性在参数 $\mathbf w$ 上）和函数空间（不确定性直接在函数 $f$ 上）。

## 2.1 权重空间：贝叶斯线性模型

模型 $f(\mathbf x)=\mathbf x^{\top}\mathbf w$，$y=f(\mathbf x)+\varepsilon$，$\varepsilon\sim\mathcal N(0,\sigma_n^2)$，先验 $\mathbf w\sim\mathcal N(\mathbf 0,\Sigma_p)$。后验仍是高斯：

$$p(\mathbf w\mid X,\mathbf y)\sim\mathcal N(\bar{\mathbf w},A^{-1}),\quad
A=\sigma_n^{-2}XX^{\top}+\Sigma_p^{-1},\quad
\bar{\mathbf w}=\sigma_n^{-2}A^{-1}X\mathbf y.$$

记住 $A$ 的结构：**数据精度 + 先验精度，精度直接相加**。注意书中设计矩阵 $X$ 是 $D\times n$，每列一个样本。

**3 点手算例子**：训练点 $(-1,-1),(0,0),(1,2)$，直线 $f=w_1+w_2x$，$\Sigma_p=I$，$\sigma_n^2=1$。残差平方和展开为 $5+3w_1^2+2w_2^2-2w_1-6w_2$，加先验配方得后验 $w_1\sim\mathcal N(1/4,1/4)$、$w_2\sim\mathcal N(1,1/3)$。与最小二乘 $(1/3,3/2)$ 比，先验把两者向 0 收缩。预测 $x_*=2$：$\bar f_*=9/4$，$\operatorname{Var}(f_*)=19/12$；预测带噪声观测 $y_*$ 方差再加 $\sigma_n^2$。

## 核技巧

把输入投影到特征空间 $\boldsymbol\phi(\mathbf x)$ 后，预测式改写后只通过内积 $\boldsymbol\phi(\mathbf x)^{\top}\Sigma_p\boldsymbol\phi(\mathbf x')$ 依赖特征，于是定义核 $k(\mathbf x,\mathbf x')=\boldsymbol\phi(\mathbf x)^{\top}\Sigma_p\boldsymbol\phi(\mathbf x')$，绕开显式特征、甚至允许无穷维。例子：二次特征 $\boldsymbol\phi(x)=(1,x,x^2)^{\top}$ 给出 $k(x,x')=1+xx'+(xx')^2$，同 3 点在 $x_*=2$ 处预测均值 $25/8$、方差 $185/24$——外推不确定性暴涨，说明**核的选择就是函数形状与外推行为的先验**。

## 2.2 函数空间：GP 定义与预测

高斯过程是随机变量的集合，其中任意有限个服从联合高斯分布；由均值函数 $m(\mathbf x)$ 与协方差函数 $k(\mathbf x,\mathbf x')$ 完全指定，记 $f\sim\mathcal{GP}(m,k)$。平方指数核 $k(\mathbf x_p,\mathbf x_q)=\sigma_f^2\exp(-\|\mathbf x_p-\mathbf x_q\|^2/2\ell^2)$：输入越近协方差越大，$\ell$ 是长度尺度，$\sigma_f^2$ 是信号方差。

含噪声观测下的预测（全章核心式）：

$$\bar{\mathbf f}_*=K(X_*,X)\big[K(X,X)+\sigma_n^2I\big]^{-1}\mathbf y,$$

$$\operatorname{cov}(\mathbf f_*)=K(X_*,X_*)-K(X_*,X)\big[K(X,X)+\sigma_n^2I\big]^{-1}K(X,X_*).$$

读法：预测均值是训练观测的线性组合，权重由「测试点与训练点的核相似度」决定；预测方差 = 先验方差 − 数据解释掉的部分，离数据越远方差越大、回到先验。

## 其余各节一句话

- **2.3 超参数**：$\ell$、$\sigma_f$、$\sigma_n$ 改变函数的光滑度与噪声解释，短 $\ell$+低噪声与长 $\ell$+高噪声可以拟合同样数据，靠边缘似然区分。
- **2.4 决策理论**：预测分布 + 损失函数 → 最优点预测；平方损失取均值，绝对损失取中位数。
- **2.6 等效核**：预测均值是观测的加权平均，权重函数可以有负瓣，与经典核平滑不同；噪声越大等效核越宽越平滑。
- **2.7 显式均值/基函数**：全局趋势用基函数建模、残差用 GP；基函数系数不确定性会给协方差加一项。
- **边缘似然**：$\log p(\mathbf y\mid X)=-\tfrac12\mathbf y^{\top}K_y^{-1}\mathbf y-\tfrac12\log|K_y|-\tfrac n2\log 2\pi$，第一项奖励拟合、第二项惩罚复杂度，是选超参数的依据。

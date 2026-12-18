# NI-RB：非侵入式降阶基代理模型

> 来源：Lindner et al., GJI 2025（DOI 10.1093/gji/ggaf166），大地电磁正演的代理模型与敏感性分析。状态：原理已拆解，指示函数等细节仍在消化中。

## 一句话主线

$$\boxed{\;\hat{\mathcal F}(\boldsymbol\eta)=\boldsymbol\Psi\,\hat{\mathbf a}(\boldsymbol\eta)\;}$$

整条 MT 响应曲线 ≈ 少数几个物理模板 $\boldsymbol\Psi$ 的线性组合，组合系数 $\hat{\mathbf a}$ 由机器学习根据电导率参数 $\boldsymbol\eta$ 猜出。

## 三个部件

1. **快照**：在参数空间采样（LHS）$\boldsymbol\eta^{(1)},\dots,\boldsymbol\eta^{(N)}$，每个都跑一次完整正演（解 PDE），得到响应曲线，排成快照矩阵 $\mathbf S$。
2. **POD 降阶**：对 $\mathbf S$ 做 SVD，左奇异向量前 $r$ 个就是模板 $\boldsymbol\Psi$；每条曲线近似为 $\boldsymbol\Psi\mathbf a$，系数 $\mathbf a=\boldsymbol\Psi^{\top}\mathbf f$。奇异值衰减越快，$r$ 越小。
3. **系数回归**：用高斯过程学 $\boldsymbol\eta\mapsto\mathbf a$ 的映射（每个系数一个 GP，Matérn 核），新参数进来先预测系数、再乘模板还原整条曲线，同时 GP 给出不确定性。

「非侵入式」指不需要改动正演求解器内部，只把它当黑盒调用。

## 敏感性分析（Sobol 指数）

代理模型便宜之后，可以大量采样算 Sobol 指数：某个参数（或参数组）对输出方差的贡献占比。一阶指数 $S_i=\operatorname{Var}(\mathbb E[Y\mid\eta_i])/\operatorname{Var}(Y)$。注意结论依赖先验分布的取法（对数均匀 vs 线性均匀会改变指数），且标量输出的定义（哪个频率、视电阻率还是相位）要先固定。

## 1D 复现的实测数字

自己写的 1D 层状 MT 复现（150 个 LHS 快照、POD $r=8$、GP 映射、约 8 秒）：视电阻率测试误差平均 0.41%、最大 2.28%，相位平均 0.10°；Sobol 指数与精确正演算出的指数三位小数一致。频率依赖明显：1 Hz 附近黏土盖层 $S_1=0.949$，0.01 Hz 时上升流区升到 0.256、围岩 0.100。

## 待弄清

- 地质单元指示函数 $\mathbf 1_{\Omega_k}(y,z)$ 如何把参数 $\boldsymbol\eta$ 写进电导率分布 $\sigma(y,z;\boldsymbol\eta)=\sum_k\eta_k\mathbf 1_{\Omega_k}+\sigma_{\text{bg}}\mathbf 1_{\text{bg}}$，以及几何固定、只有电导率可变这一前提的适用边界。
- 降维前提何时失效：参数维度或几何复杂度上升时，快照成本与模板数如何增长。

# 融合真实结构与岩石物理信息的三维大地电磁约束反演：铜陵矿集区案例（精读稿）

**原文**：Kong, R. et al. (2026). 3D magnetotelluric constrained inversion integrating realistic structural and rock-physics information: A case study in the Tongling ore district. *Geophysics*, 91(5), B185–B210. DOI: 10.1190/geo-2024-0797。原文版权归 SEG，本文为逐节译述（用自己的话转述）与公式推导讲解，不提供逐句全文译本。

**一句话**：三维 MT 反演非唯一、光滑正则化把边界抹糊幅值压低；本文在非结构四面体网格上，把结构先验（交叉梯度管界面几何）与岩石物理先验（GFCM 聚类管电阻率取值）同时写进目标函数，用 Gauss–Newton 求解，合成试验和铜陵实测都显示模型边界更锐、幅值更准——但先验的质量决定一切。

---

## 1 逐节译述

### 1.1 引言：为什么现有三维反演不够

复杂地质环境有两重困难：地表地形起伏（高频信号受地形影响，深部目标在极端地形区也不能忽略地形），地下电性结构复杂三维。早期 1D/2D 解释忽略地形，经常给出不准甚至错误的结论。2015 年前三维 MT 软件多用结构化六面体或八叉树网格，生成简单、可局部加密，但贴合弯曲地形和复杂地质体边界先天吃力；非结构四面体网格能离散任意几何，2015 年后逐渐普及。

但作者指出一个缺口：现有四面体三维 MT 反演软件基本不支持把真实地质与岩石物理先验加进来（文中表 1 逐个软件核对）。而先验恰恰是压制非唯一性的关键：地震等资料能可靠给出断层、Moho 等关键界面的形态位置；地表露头和钻孔岩样能给出电导率的岩石物理数值。不把这些用上，反演模型可能与已知地质对不上。

本文方案三件套：(1) **嵌套网格**——反演域用较稀疏的四面体反演网格，接收点附近二分加密生成更细的正演网格，两套网格间电导率精确映射，消除参数不一致带来的数值误差，稀疏反演网格同时缓解病态性；(2) **交叉梯度约束**引入界面信息；(3) **GFCM 约束**引入岩石物理信息。Gauss–Newton 极小化目标函数。先合成试验（含非理想先验的压力测试），再用于铜陵。

### 1.2 方法

#### 1.2.1 四项目标函数（式 1–4）

$$\varphi(\mathbf m)=\varphi_d(\mathbf m)+\alpha\varphi_m(\mathbf m)+\beta\varphi_{cg}(\mathbf m)+\gamma\varphi_{gfcm}(\mathbf m)\tag{1}$$

$\varphi_d$ 数据拟合、$\varphi_m$ 模型粗糙度、$\varphi_{cg}$ 交叉梯度、$\varphi_{gfcm}$ GFCM 聚类，$\alpha,\beta,\gamma$ 是三个折中参数。模型参数 $\mathbf m$ 是电导率 $\sigma$ 的有界对数变换（式 2，Kim & Kim 2011）：

$$m=\frac{1}{p}\ln\frac{\sigma-a}{\,b-\sigma\,},\qquad a<\sigma<b$$

$a,b$ 是电导率上下界，$p$ 控制变换陡峭程度，本文 $p=1$，电阻率限制在 1–10000 Ω·m。为什么这样变换：$\sigma\to a^+$ 时 $m\to-\infty$，$\sigma\to b^-$ 时 $m\to+\infty$，无约束的 $m$ 永远映射回 $(a,b)$ 内的 $\sigma$，等于把上下界约束内嵌进参数化，不需要在优化里额外处理不等式；对数尺度则让 10 与 1000 Ω·m 的相对变化同等对待。

数据拟合项（式 3）：$\varphi_d(\mathbf m)=\|W_d(\mathbf f(\mathbf m)-\mathbf d_{obs})\|_2^2$，$W_d$ 对角元是观测数据标准差的倒数，$\mathbf f(\mathbf m)$ 是正演算子（作者此前开发的棱边有限元求解器，Ren et al. 2013）。**注意这里和 Usui 那篇的接口**：$W_d$ 里的标准差正是传递函数标准误；SE 估小了，$\varphi_d$ 权重过大，先验项被压制；SE 估大了，先验说了算。

粗糙度项（式 4）：$\varphi_m(\mathbf m)=\|W_m(\mathbf m-\mathbf m_{ref})\|_2^2$，参考模型取均匀半空间，$W_m$ 由每个四面体单元与其共节点邻居构造（Liu et al. 2019 方法）。

#### 1.2.2 交叉梯度：只对齐界面，不对齐数值（式 5–9）

交叉梯度函数（Gallardo & Meju 2003）定义为两个模型梯度的叉乘（式 5）：

$$\mathbf G=\nabla m(x,y,z)\times\nabla m_s(x,y,z)$$

$m_s$ 是由地质/地球物理资料得到的固定先验模型（本文用地震速度模型）。约束项是它的模平方（式 6）：$\varphi_{cg}=\|\mathbf G\|^2=\|W_x\mathbf m\|^2+\|W_y\mathbf m\|^2+\|W_z\mathbf m\|^2$，其中（式 7–9）：

$$W_x=\mathrm{diag}(L_z\mathbf m_s)L_y-\mathrm{diag}(L_y\mathbf m_s)L_z,\quad\text{（}W_y,W_z\text{ 轮换指标）}$$

$L_x,L_y,L_z$ 是四面体网格上的空间梯度算子（Lelièvre & Farquharson 2013 的邻域线性拟合方法）。

**推导它在惩罚什么**：叉乘的三个分量是 $G_x=\partial_y m\,\partial_z m_s-\partial_z m\,\partial_y m_s$ 等，正是式 (7)–(9) 的分量形式：$W_x\mathbf m$ 的第 $i$ 个分量 $=(L_z\mathbf m_s)_i(L_y\mathbf m)_i-(L_y\mathbf m_s)_i(L_z\mathbf m)_i$。模平方有恒等式：

$$\|\nabla m\times\nabla m_s\|^2=\|\nabla m\|^2\|\nabla m_s\|^2\sin^2\phi$$

$\phi$ 是两梯度夹角。于是：$\phi=0$ 或 $180°$（梯度平行/反平行）惩罚为零；$\phi=90°$ 惩罚最大。梯度方向垂直于界面，所以惩罚为零 ⟺ 两模型界面方向一致。配套代码数值验证：$\|\nabla m\|=2,\|\nabla m_s\|=1$ 时夹角 0/30/60/90/180° 的惩罚为 0/1/3/4/0，与 $4\sin^2\phi$ 一致。

三个推论要记牢：(1) 它**不要求** $m$ 与 $m_s$ 数值相关，速度高低与电阻率高低可以正相关也可以负相关（反平行也零惩罚），只要求突变发生在同一面上；(2) 先验模型平坦处 $\nabla m_s=0$，惩罚自动为零——没有界面信息的地方不约束；(3) 它是“弱”约束：满足约束的模型仍很多，作者合成试验里交叉梯度权重 $\lambda_\beta$ 要取到 1000–10000 才压得动（见 1.2.4）。

#### 1.2.3 GFCM：把电阻率拉向地质类的中心（式 10–12）

设研究区有 $C$ 类地质单元，先验中心 $\mathbf t=[t_1,\dots,t_C]$（岩石物理给出的电导率/电阻率代表值），GFCM 项（Sun & Li 2015，式 10）：

$$\varphi_{gfcm}(\mathbf m)=\sum_{i=1}^{M}\sum_{j=1}^{C}u_{ij}^{q}\,\|m_i-v_j\|^2+\sum_{j=1}^{C}\eta_j\|v_j-t_j\|^2$$

$M$ 是模型参数个数，$v_j$ 是第 $j$ 类的聚类中心，$u_{ij}$ 是单元 $i$ 属于第 $j$ 类的隶属度（$\sum_j u_{ij}=1$），$q$ 是模糊参数（通常取 2），$\eta_j$ 按先验中心 $t_j$ 的可信度加权：可信给大 $\eta_j$，未知/不可靠给 $\eta_j=0$（此时该类中心完全由数据决定，退化为普通模糊聚类）。

两项分工：第一项鼓励每个单元的 $m_i$ 靠近某个中心，参数分布从连续一片收缩成 $C$ 个集中的峰，边界自然变锐、幅值不再被光滑化压低；第二项是“引导”——中心 $v_j$ 可以被数据拉动，但不能离先验 $t_j$ 太远。

**隶属度公式推导**（式 11）：固定 $\mathbf m,\mathbf v$，对每个单元 $i$ 极小化 $\sum_j u_{ij}^q d_{ij}^2$（$d_{ij}=|m_i-v_j|$），约束 $\sum_j u_{ij}=1$。拉格朗日函数 $\mathcal L=\sum_j u_{ij}^q d_{ij}^2+\lambda(\sum_j u_{ij}-1)$，对 $u_{ij}$ 求导：$q\,u_{ij}^{q-1}d_{ij}^2+\lambda=0\Rightarrow u_{ij}\propto d_{ij}^{-2/(q-1)}$；再用归一化定比例系数：

$$u_{ij}=\frac{d_{ij}^{-2/(q-1)}}{\sum_{k=1}^{C}d_{ik}^{-2/(q-1)}}$$

$q=2$ 时指数为 2：隶属度与距离平方成反比再归一化。代码例子：中心取 $\log_{10}\rho=1,2,3$（10/100/1000 Ω·m），电阻率 30 Ω·m 的单元隶属度为 (0.518, 0.431, 0.051)——它同时“像”低阻类和背景类，这正是模糊隶属比硬分类更符合地质过渡带的地方；100 Ω·m 则隶属度 (0,1,0)。

**中心更新推导**（式 12）：固定 $\mathbf m,\mathbf u$，对 $v_j$ 求导：$-2\sum_i u_{ij}^q(m_i-v_j)+2\eta_j(v_j-t_j)=0$，解出

$$v_j=\frac{\sum_i u_{ij}^q m_i+\eta_j t_j}{\sum_i u_{ij}^q+\eta_j}$$

即数据加权平均与先验中心按 $\eta_j$ 加权混合。$\eta_j\to\infty$ 时 $v_j\to t_j$（先验钉死），$\eta_j=0$ 时纯数据驱动。反演迭代中 $u_{ij}$ 与 $v_j$ 每轮交替更新（附录 B 流程）。

#### 1.2.4 Gauss–Newton 求解与折中参数（式 13、14、A-1）

极小化式 (1) 用 Gauss–Newton：每步把正演线性化 $\mathbf f(\mathbf m+\delta\mathbf m)\approx\mathbf f(\mathbf m)+J\delta\mathbf m$（$J$ 是灵敏度矩阵，显式形成并存储），各约束项本身是二次型，于是每步解一个线性正规方程（式 13，整理后）：

$$\left[J^\top C_d^{-1}J+\alpha C_m^{-1}+\beta C_s^{-1}+\gamma\sum_{j=1}^{C}U_j\right]\delta\mathbf m=-J^\top C_d^{-1}\big(\mathbf f(\mathbf m)-\mathbf d_{obs}\big)-\alpha C_m^{-1}(\mathbf m-\mathbf m_{ref})-\beta C_s^{-1}\mathbf m-\gamma\sum_{j=1}^{C}U_j(\mathbf m-v_j\mathbf 1)$$

其中 $C_d^{-1}=W_d^\top W_d$、$C_m^{-1}=W_m^\top W_m$、$C_s^{-1}=W_x^\top W_x+W_y^\top W_y+W_z^\top W_z$，$U_j=\mathrm{diag}(u_{1j}^q,\dots,u_{Mj}^q)$（式 14）。读法：左端是四项各自的“刚度”相加，右端是四项各自的梯度（负号）相加——每项都在把模型往自己满意的方向拉，$\alpha,\beta,\gamma$ 决定谁嗓门大。实际求解用预条件共轭梯度（PCG）加线搜索定步长（附录 B），迭代至 rms 达目标或达最大迭代数（合成试验上限 20 次、目标 rms=1）。

折中参数没有客观准则：附录 A 式 (A-1) 用随机向量迹估计给出量级平衡的初值，形式为 $\alpha\propto(\lambda/c^n)\cdot\|W_dJ\mathbf x\|^2/\|W_m\mathbf x\|^2$（$\mathbf x$ 为 [0,1] 均匀随机列向量，用随机化避免对稠密矩阵 $W_dJ$ 直接运算；$n$ 为迭代次数，$c>0$ 控制衰减），$\beta,\gamma$ 同理。作者推荐粗糙度与 GFCM 取 $\lambda=1,c=2$，交叉梯度取 $\lambda\ge1000,c=1$ 或 2，并明说仍需多次试验调优：rms 降得太慢说明约束太强，减小 $\lambda$ 或增大 $c$；约束影响太弱则反之。**这是全篇最主观的一环**，记住。

### 1.3 合成试验

统一设置：空气电阻率 $10^8$ Ω·m，阻抗加 5% 高斯噪声，初始模型 100 Ω·m 均匀半空间，电阻率限制 1–10000 Ω·m，中南大学高性能平台（单节点 48 核、192 GB）；反演网格 <30 万四面体、正演网格 ≤50 万，接收点附近单元 10–50 m。运行时间未报告。

**试验 1：起伏地形双块体**。地形高差 2 km，100 Ω·m 背景中埋 15×15×8 km 的 10 Ω·m 低阻体和 1000 Ω·m 高阻体（中心深 7 km），77 个测点（间距 5 km），0.001–10 Hz 共 16 个频率。结构先验用与真模型同几何的速度模型（低速 3000、高速度 5000 m/s），岩石物理先验中心 10/100/1000 Ω·m——注意这是**理想先验**（真几何+真中心）。结果：

- 无约束：高阻体只恢复到约 300 Ω·m（真值 1000），边界很糊、低阻体下边界向下拖尾；低阻体中心恢复到 10 Ω·m（MT 对导体更灵敏）。
- 交叉梯度：边界变清晰贴近真值，高阻恢复到约 400 Ω·m。
- GFCM：两异常边界都很清晰，低阻≈10、高阻≈1000 Ω·m，接近真值。
- 双约束：结构与幅值都最好，异常最聚焦。
- 忽略地形：地表出现显著假异常，尤其地形起伏大处。
- 迭代次数：无约束 4 次收敛，交叉梯度 5 次，GFCM 8 次，双约束 11 次——先验越强，数据项对更新方向的影响越被稀释，迭代越多。
- 模型 rms（表 2，定义文中未给出）：无约束 113.6，速度约束 110.4，岩石物理 108.9，双约束 103.6，忽略地形 125.4（最差）；数据拟合 rms 都≈1。

**附录 C 非理想先验压力测试**（这部分很诚实，值得细看）：速度模型不完整（缺高阻体对应高速异常）时，低阻体边界仍变清晰、高阻体仍糊——有用的先验只帮它覆盖的那部分；速度模型错误（低速体与低阻体错位）时，低阻体被垂向拉伸去迁就错误结构，模型 rms 111.2 仍低于无约束但形态已被污染；再加 GFCM 可部分纠正这种拉伸。聚类中心不完整（只给 1000/100 Ω·m、第三类 $\eta=0$）时高阻恢复到 700 Ω·m；聚类中心错误（30/100/300 Ω·m，权重都给满）时高阻被拉到错误的 300 Ω·m，低阻体里混入大量 30 Ω·m 单元——**错误先验会被忠实执行**，数据只能在灵敏度高的地方（低阻体）部分抵抗。

**试验 2：起伏地形层状模型**。地形高差 3.5 km，四层电阻率自上而下 10000/1000/100/10 Ω·m，171 个测点（间距 15 km），0.0001–0.1 Hz 共 16 频率；反演网格 184,488、正演网格 478,512 个四面体；速度先验 6000/5000/4000/3000 m/s，聚类中心 10000/1000/100/10 Ω·m。无约束恢复为约 5000/500/70/30 Ω·m，幅值系统性向中间收缩、界面糊；交叉梯度改善界面（尤其二、三层之间）；GFCM 使四层幅值接近真值、边界清晰；双约束最优。模型 rms（表 3）：2573→交叉梯度 2318、GFCM 2340、双约束 2240、忽略地形 2979；双约束数据 rms 1.05（略高于 1，约束与数据有轻微冲突）。

### 1.4 铜陵实测

铜陵位于安徽、长江中下游成矿带、华南克拉通北缘，早中生代构造与岩浆活动强，成矿与岩浆活动关系密切。SinoProbe 项目数据：6 条剖面共 51 个测点，每点采集 >20 小时，0.00055–320 Hz 共 24 个频率；此前只有二维反演，作者认为不足以反映真实三维结构。

先验怎么来的，要看清：研究区没有真正反演得到的三维速度模型。结构先验是把地震反射 PSTM 时间剖面解释出的主要断层（铜陵中央断层 TCF、丁桥—大卉断层 DDF 等）和上/中/下地壳界面，用平均地壳速度约 6000 m/s 做时深转换，再拼构成三维速度模型。GFCM 的 7 个聚类中心 1、3、15、75、175、750、3000 Ω·m 来自近一维测点的一维反演聚类，加无约束反演中许多单元电阻率接近 1 Ω·m 的观察——**不是岩样实测**，$\eta_j$ 取值未报告。反演域 70×80×30 km，正演网格 360,462、反演网格 287,292 个四面体，真实地形纳入（区内高差 <200 m，影响小）；假定数据含 5% 噪声。

四种方案数据拟合 rms：无约束 2.02，交叉梯度 2.57（3 个测点 rms>4，结构权重过大伤拟合），GFCM 2.03，双约束 2.19（无测点 >4），作者取双约束为优选模型。注意 rms≈2 意味着在假定 5% 误差下拟合差是期望的约 2 倍——误差可能被低估，或存在静态位移/各向异性等未建模效应，文中未讨论。

优选模型识别 5 个低阻异常 C1–C5：C1 约 10 Ω·m、深约 23 km，解释为下地壳含成矿物质的部分熔融区；C2–C4 约 10 Ω·m、深 10–15 km（中地壳），空间上与 C1 相连，解释为热液流体上升通道，向上连接 TCF、DDF 断层（0–10 km）；C5 约 1 Ω·m、深约 8 km，与阳新—常州断层 YCF 空间对应，解释为含矿流体通道，其上方地表形成矿床。已知矿床主要分布在断层附近，与该解释一致。敏感性检验：把 C1–C5 逐个改成 1000 Ω·m 重算正演，rms 最大增量 C1 仅 0.23（3 个测点）、C2/C3 为 0.34/0.58、C4 为 0.60、C5 达 2.7——数据对 C5 强敏感，对 23 km 深的 C1 只是弱敏感。成因讨论把 C1 与加厚/拆沉下地壳部分熔融形成埃达克质岩浆的区域模型联系起来。

### 1.5 结论

作者结论：四面体网格+嵌套网格处理复杂地形，交叉梯度引入地震速度结构、GFCM 引入岩石物理统计信息，Gauss–Newton 求解；合成试验验证有效，铜陵应用得到更可靠的三维电性模型，提示深部热液沿通道与断层上升成矿，与矿床沿断层分布的地面观察一致。作者自陈两点未来工作：岩石物理约束对浅部 AMT 尤其有价值但本文缺 AMT 案例；地震-MT 联合反演因缺地震数据未做。数据与材料可向通讯作者索取。

---

## 2 分析：贡献、循环论证风险与多解性

**贡献定位**：交叉梯度（2003）和 GFCM（2015）都不是新工具；新颖性在组合实现——四面体网格上同时装入结构+岩石物理两类真实先验、嵌套网格保证正演精度、并在真实矿区落地。合成试验的设计（四方案对照+忽略地形对照+附录 C 非理想先验）是扎实的，尤其附录 C 主动展示错误先验的伤害，这一点值得肯定。

**三处循环论证风险，读铜陵结论时必须打折**：

1. **聚类中心源自 MT 数据本身**（一维反演+无约束反演），不是独立岩样/测井物性。用数据自己导出的中心再约束同一数据的反演，模型变“聚焦”有一部分是自我强化，不能全部记为先验带来的新信息。
2. **结构先验含解释成分**：断层是地震剖面解释结果，时深转换用单一平均速度 6000 m/s。反演后“电性边界与断层对齐”有一部分是交叉梯度强制对齐的结果，再用它论证流体沿断层上升，证据链不独立。
3. **合成试验用理想先验**（真几何速度模型+真聚类中心），增益是上限而非典型值；附录 C 显示先验错误时形态被污染、幅值被拉向错误中心。

**多解性与证据强度**：C1（23 km、10 Ω·m）敏感性 Δrms 最大仅 0.23，51 个测点对 70×80 km 域、23 km 深的约束本就稀疏；低阻成因（部分熔融、盐水流体、石墨/硫化物、蚀变）文中未做多解讨论，直接选了部分熔融。rms≈2 与假定 5% 噪声不自洽，静态位移与各向异性未讨论。折中参数靠量级公式+人工调 $\lambda,c$，无客观选择准则，交叉梯度 $\lambda_\beta$ 从合成的 10000 到铜陵双约束的 1000，跨案例不可比。计算量（墙钟时间）未报告，单卡/单机不可复现性无法评估。

**对玉龙的可用部分**：框架思想可搬、实现不可直接搬（你用 ModEM 结构化网格）。可搬的是纪律：(1) 先验写成显式约束项并做有/无对照，比较数据拟合差，拟合显著变差即先验与数据冲突；(2) GFCM 中心应来自钻孔岩心/测井的独立物性统计，而不是反演结果本身，否则重蹈铜陵的循环；(3) 每个被解释的异常做敏感性检验（改掉它 rms 涨多少），像 C1 那样 Δrms 只有 0.23 的深部异常，解释措辞必须降级；(4) 附录 C 的教训：先验权重 $\eta_j$、$\lambda_\beta$ 给多大，本质是在声明你对先验的信任度，要写进论文并做敏感性扫描。

## 上传前补充（2026-12-27）：公式补桥与逻辑修正

> 本节为上传学习网站时对原精读稿的逐式审计补充：补符号定义、维度与量纲、推导跳步和逻辑链缺口，并修正个别表述。补充均为原理说明或示意验算，不冒充论文报告的做法或数值；标注「须核原文」处表示原稿未报告、复现前应回原文确认。与正文表述冲突处以本节为准。

### T1. 锚点：1.2.1 四项目标函数（式 1–4）

> 维度约定（原理补充）：$\mathbf m\in\mathbb R^M$（$M$ 为反演单元数），数据向量 $\mathbf d_{obs}\in\mathbb R^{N_d}$ 必须理解为阻抗实部/虚部堆叠后的实向量，否则正规方程里应是共轭转置 $J^H$ 而非 $J^\top$；相应地 $W_d$ 是 $N_d\times N_d$ 对角阵、$J$ 是 $N_d\times M$、$L_x,L_y,L_z,W_x,W_y,W_z,U_j$ 都是 $M\times M$（每个单元一个梯度/隶属度权重）。rms 的定义是 $\mathrm{rms}=\sqrt{\varphi_d/N_d}$：SE 估准时 $\varphi_d$ 期望约 $N_d$、rms 约 1，且 rms 的抽样波动约 $1/\sqrt{2N_d}$，$N_d$ 上千时 rms $=2.02$（铜陵无约束）绝不是噪声涨落，而是误差被低估或存在未建模效应——正文的质疑由此而来。量纲上 $\varphi_d$ 无量纲（$W_d$ 含 $1/\text{SE}$），$\varphi_{gfcm}$ 无量纲（$m$ 无量纲），但 $\varphi_{cg}=\|\nabla m\times\nabla m_s\|^2$ 含 $\nabla m_s$ 的量纲：$m_s$ 若是未归一化的速度（m/s），$\nabla m_s$ 量纲为 $\text{s}^{-1}$，$\varphi_{cg}$ 量纲为 $\text{m}^{-2}\text{s}^{-2}$，于是 $\beta$ 必须带相反量纲才能与 $\varphi_d$ 相加。**精读稿未说明 $m_s$ 是否归一化**；这直接决定 $\beta$（及 $\lambda_\beta$ 取 $10^3$–$10^4$）的数值含义，跨案例比较 $\lambda_\beta$ 前必须先确认这一点。同理 $\alpha,\gamma$ 的数值依赖 $W_m$ 的构造与单元数 $M$，不是普适常数。

### T2. 锚点：1.2.1 有界对数变换（式 2）

> 电阻率限制 $1$–$10000\ \Omega\cdot\text{m}$ 换算到电导率 $\sigma=1/\rho$ 是 $a=10^{-4}\ \text{S/m}$、$b=1\ \text{S/m}$（注意上下界互换）。变换的导数
> $$\frac{dm}{d\sigma}=\frac1p\Big(\frac1{\sigma-a}+\frac1{b-\sigma}\Big)=\frac{b-a}{p(\sigma-a)(b-\sigma)},\qquad \frac{d\sigma}{dm}=p\,\frac{(\sigma-a)(b-\sigma)}{b-a}.$$
> 正演对 $\mathbf m$ 的灵敏度必须链式包含这一因子：$J=\partial\mathbf f/\partial\mathbf m=(\partial\mathbf f/\partial\boldsymbol\sigma_{\text{正演}})\,P\,\mathrm{diag}(d\sigma_i/dm_i)$，其中 $P$ 是反演网格到正演（嵌套加密）网格的映射矩阵——正文「电导率精确映射」在公式上就是这个 $P$，精读稿未给出其构造。小数值例（$p=1$）：$\rho=100\ \Omega\cdot\text{m}$ 时 $\sigma=0.01$，$m=\ln\frac{0.01-10^{-4}}{1-0.01}\approx-4.61$，$d\sigma/dm\approx0.0098$；$\rho=1000$ 时 $m\approx-7.01$。可见 $m$ 大致是 $\ln\sigma$ 平移，符号与 $\log_{10}\rho$ 相反、尺度差 $\ln10$。贴界后果：$\sigma\to a$ 或 $b$ 时 $d\sigma/dm\to0$，该单元对数据的灵敏度被参数化自动关掉，梯度消失、模型容易「粘」在界上出不来；铜陵 GFCM 中心取到 $1\ \Omega\cdot\text{m}$（即 $\sigma=b$ 的界）时尤其要注意，中心本身落在变换的奇点上，$t_j$ 换算到 $m$ 空间为 $+\infty$，实现上必然做了截断，精读稿未报告如何处理。

### T3. 锚点：1.2.1 粗糙度项（式 4）

> 式 (4) 的读法取决于 $W_m$：若 $W_m$ 的行是相邻单元差分（粗糙度算子），则均匀参考模型满足 $W_m\mathbf m_{ref}=0$，$\mathbf m_{ref}$ 实际不起作用，惩罚的只是模型的不光滑程度，常数平移整个模型不付代价；若 $W_m$ 含对角（阻尼）成分，惩罚的则是模型偏离 $\mathbf m_{ref}$ 的程度，会把幅值往参考值拉。两种情形下 $\alpha$ 的含义和「无约束反演幅值被压低」的归因都不同。精读稿只说 $W_m$ 由共节点邻居构造、未给行结构，也未给 $\mathbf m_{ref}$ 在 $m$ 空间的数值（均匀半空间电阻率多少），复现与归因前须核原文。记号 $C_m^{-1}=W_m^\top W_m$ 也不意味着它可逆：纯差分型 $W_m$ 对常数模型零响应，$C_m^{-1}$ 奇异，整体可解性靠数据项与 GFCM 项补足（见 T8）。

### T4. 锚点：1.2.2 交叉梯度（式 5–9）

> 关键在 $\mathbf m_s$ 固定：$W_x,W_y,W_z$ 只依赖 $\mathbf m_s$，对 $\mathbf m$ 是常矩阵，于是 $\varphi_{cg}=\mathbf m^\top C_s^{-1}\mathbf m$（$C_s^{-1}=W_x^\top W_x+W_y^\top W_y+W_z^\top W_z$）是 $\mathbf m$ 的二次型，梯度 $2C_s^{-1}\mathbf m$、Hessian $2C_s^{-1}$，Gauss–Newton 对这一项是精确的；若将来做地震-MT 联合反演让 $\mathbf m_s$ 也成为未知数，$\varphi_{cg}$ 立刻变成四次型，这套线性化不再成立。零空间：只要处处 $\nabla m\parallel\nabla m_s$ 惩罚即为零，例如 $m=F(m_s)$（任意单调或非单调函数 $F$）或 $m$ 为常数——所以交叉梯度对模型的整体幅值、偏移完全不设防，这正是它必须与 GFCM 或数据项配合的原因。二维小例子：$\nabla m_s=(1,0)$ 时 $\nabla m=(2,0)$ 与 $(-2,0)$ 惩罚均为 0（界面同向、数值可正可负相关），$\nabla m=(0,2)$ 惩罚为 $(0\cdot0-2\cdot1)^2=4$（界面垂直，最大）。离散化提醒：$\varphi_{cg}$ 写成逐单元求和 $\sum_i|G_i|^2$ 而非体积加权积分 $\sum_i|G_i|^2\mathrm{Vol}_i$ 时，加密区域（接收点附近、地表）的单元数多、权重被人为放大，且整体量级随 $M$ 增长、$\beta$ 必须随网格重标定；精读稿未报告 $L_x,L_y,L_z$ 是否含体积/距离归一化，属须核原文项。$m$ 在四面体单元内为常数、真实梯度只存在于面上的分布意义下，$L$ 算子是邻域线性拟合的离散近似，其精度决定界面对齐的精度上限。

### T5. 锚点：1.2.3 GFCM 项（式 10）

> 式 (10) 中 $\|m_i-v_j\|^2$ 要求 $v_j,t_j$ 与 $m_i$ 同坐标，即先把岩石物理中心从电阻率换算到 $m$ 空间：$\rho=10,100,1000\ \Omega\cdot\text{m}$ 对应 $\sigma=0.1,0.01,0.001\ \text{S/m}$，再经式 (2)（$p=1$，$a=10^{-4}$，$b=1$）得 $m\approx-2.20,-4.61,-7.01$。正文隶属度例子用的 $\log_{10}\rho=1,2,3$ 与这组数近似仿射相关（符号相反、间隔约 $\ln10\approx2.30$ 对 $2.41,2.41$），所以例子算出的隶属度 $(0.518,0.431,0.051)$ 与在 $m$ 空间计算的结果接近但不恒等；靠近界 $a,b$ 时有界变换的非线性增强，两套坐标的距离比明显不同，隶属度不能混算。铜陵 7 个中心 $1,3,15,75,175,750,3000\ \Omega\cdot\text{m}$ 同理须逐个换算，其中 $1\ \Omega\cdot\text{m}$ 落在界上（见 T2）。精读稿未报告原文的换算与截断做法。

### T6. 锚点：1.2.3 隶属度公式推导（式 11）

> 式 (11) 只在 $q>1$ 且所有 $d_{ij}>0$ 时按字面成立。$q>1$ 保证 $\sum_j u_{ij}^q d_{ij}^2$ 对 $\mathbf u_i$ 是凸函数、驻点即极小点；拉格朗日条件 $q u_{ij}^{q-1}d_{ij}^2+\lambda=0$ 要求 $\lambda<0$（写成 $-\lambda$ 的约定则相反，不影响结果）。若某单元恰与中心重合 $d_{ij}=0$，公式出现 $0^{-2/(q-1)}$，正确读法是取极限：该类隶属度 $\to1$、其余 $\to0$，正文「100 Ω·m 隶属度 $(0,1,0)$」正是这个极限，实现上需对 $d_{ij}=0$ 单独分支。$q$ 控制模糊程度：距离为 $1,2$ 的两类，$q=1.5$ 时隶属度 $(0.94,0.06)$（近硬分类），$q=2$ 时 $(0.80,0.20)$，$q=3$ 时 $(0.67,0.33)$，$q\to\infty$ 时趋于均匀 $(0.5,0.5)$（完全不分类）；$q\to1^+$ 时指数 $2/(q-1)\to\infty$，退化为最近中心硬分配。$q$ 取 2 是惯例而非推导结果，精读稿未报告原文是否做过 $q$ 的敏感性测试。

### T7. 锚点：1.2.3 中心更新推导（式 12）

> 式 (12) 是加权平均，权重分别是数据侧的 $\sum_i u_{ij}^q$ 与先验侧的 $\eta_j$。铜陵 $M\approx2.9\times10^5$ 个单元、$C=7$ 类，$\sum_i u_{ij}^q$ 典型量级 $10^4$，所以 $\eta_j$ 若取 $O(1)$ 实际上等于没有先验引导，要让先验中心有可见影响 $\eta_j$ 必须与单元数同量级标定；$\eta_j$ 的数值因此强依赖网格规模，精读稿未报告铜陵的 $\eta_j$ 取值，「可信度加权」目前不可复现。若某类 $\sum_i u_{ij}^q\approx0$ 且 $\eta_j=0$，式 (12) 成为 $0/0$（空类），实现上须保留旧中心或删类，精读稿未提。另外式 (10) 第一项逐单元等权求和，四面体体积相差悬殊时（接收点附近 $10$–$50$ m 单元 vs 深部大单元），小单元密集区在聚类中话语权过大，中心 $v_j$ 偏向浅部/接收点附近的电阻率分布；是否用体积加权精读稿未报告，属须核原文项——这与 T4 中交叉梯度的网格依赖是同一类问题。

### T8. 锚点：1.2.4 Gauss–Newton 求解（式 13、14）

> 式 (13) 的来历是极小化 $\delta\mathbf m$ 的二次模型
> $$Q(\delta\mathbf m)=\|W_d(\mathbf r+J\delta\mathbf m)\|^2+\alpha\|W_m(\mathbf m+\delta\mathbf m-\mathbf m_{ref})\|^2+\beta\sum_{k=x,y,z}\|W_k(\mathbf m+\delta\mathbf m)\|^2+\gamma\sum_j\|U_j^{1/2}(\mathbf m+\delta\mathbf m-v_j\mathbf 1)\|^2,$$
> 其中 $\mathbf r=\mathbf f(\mathbf m)-\mathbf d_{obs}$。对 $\delta\mathbf m$ 求导、除以 2、令其为零即得式 (13)——所以右端是四项**半梯度**的负值，正文「梯度相加」的说法差一个公共因子 2，不影响解。一步之内 $u_{ij},v_j$ 被冻结：依据是包络定理——在 $u,v$ 已对当前 $\mathbf m$ 取最优时，$\varphi_{gfcm}$ 对 $\mathbf m$ 的全导数等于固定 $u,v$ 的偏导数 $2\sum_jU_j(\mathbf m-v_j\mathbf 1)$，一阶上无误差；但 Hessian 忽略了 $du/d\mathbf m,dv/d\mathbf m$，这是 Gauss–Newton 式近似，GFCM 越强（$\gamma$ 越大）近似越粗，靠线搜索步长 $\mathbf m\leftarrow\mathbf m+\tau\delta\mathbf m$（$\tau\le1$，式 13 中未出现）兜底，$u,v$ 在每步后交替更新。系数矩阵正定性：$C_m^{-1},C_s^{-1}$ 都可能奇异（T3、T4），$J^\top C_d^{-1}J$ 对深部不灵敏单元接近零，真正保证对角占优的是 GFCM 项 $\gamma\sum_jU_j$，其对角元 $\gamma\sum_j u_{ij}^q>0$ 对每个单元都成立；$\gamma=0$ 且 $\alpha,\beta$ 只含差分型算子时，PCG 面对的可能是半正定系统，预条件子与停止准则的选择就变得关键，精读稿未报告。

### T9. 锚点：1.2.4 折中参数随机迹估计（式 A-1）

> 随机迹估计 $\mathbb E[\mathbf x^\top A\mathbf x]=\mathrm{tr}(A)$ 要求 $\mathbb E[\mathbf x\mathbf x^\top]=\mathbf I$（如 $\pm1$ 的 Rademacher 向量或标准高斯）。若 $\mathbf x$ 各分量独立服从 $[0,1]$ 均匀分布，则 $\mathbb E[\mathbf x\mathbf x^\top]=\frac1{12}\mathbf I+\frac14\mathbf 1\mathbf 1^\top$，于是
> $$\mathbb E\|A\mathbf x\|^2=\tfrac1{12}\|A\|_F^2+\tfrac14\|A\mathbf 1\|^2,$$
> 比纯迹多出一项 $\|A\mathbf 1\|^2/4$（模型整体平移方向的响应）。小例子：$A=\mathbf I_3$ 时 $\mathbb E\|\mathbf x\|^2=3\times\frac13=1$，公式给出 $\frac{3}{12}+\frac34=1$，验算一致。所以式 (A-1) 的比值只是量级平衡的启发式（分子分母同带此偏差、部分抵消），不是无偏估计；若原文实际用了中心化或 $\pm1$ 随机向量，则精读稿的转述有误，须核原文。$\lambda/c^n$ 中 $c>1$ 使折中参数随迭代次数 $n$ 几何衰减：前期先验强、把模型拉向地质结构，后期数据项权重相对上升、精修拟合；$c=2$ 时第 10 次迭代约束已衰减为初始的约 $1/1000$，这解释了为何「迭代次数」与「约束强度」在正文试验中耦合出现，比较不同方案的迭代数时不能只看收敛快慢。

## 附：可运行代码

tongling_constrained_examples.py：交叉梯度惩罚与 GFCM 隶属度数值验证，运行 python3 tongling_constrained_examples.py。完整脚本也可下载：[tongling_constrained_examples.py](../examples/tongling_constrained_examples.py)。

```python
"""铜陵约束反演玩具验证（Kong et al. 2026 式5-12）。

1) 交叉梯度惩罚 |grad m x grad m_s|^2 = |grad m|^2 |grad m_s|^2 sin^2(phi)。
2) GFCM 隶属度 u_ij = d_ij^(-2/(q-1)) / sum_k d_ik^(-2/(q-1))，q=2。
生成 assets/cross-gradient-penalty.svg 与 assets/gfcm-membership.svg。
运行：python3 examples/tongling_constrained_examples.py（在仓库根目录）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 交叉梯度 ----------
print("cross-gradient penalty |t|^2, |grad m|=2, |grad m_s|=1:")
for deg in [0, 30, 60, 90, 180]:
    phi = np.deg2rad(deg)
    a = np.array([2.0, 0, 0]); b = np.array([np.cos(phi), np.sin(phi), 0])
    t = np.cross(a, b)
    print(f"  phi={deg:3d} deg: |t|^2={np.dot(t, t):.3f} (4 sin^2 phi={4*np.sin(phi)**2:.3f})")

phi = np.linspace(0, np.pi, 361)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(np.rad2deg(phi), 4 * np.sin(phi) ** 2, color="#4477aa")
ax.set_xlabel("angle between gradients (deg)")
ax.set_ylabel("|grad m x grad m_s|^2")
ax.set_title("cross-gradient penalty: zero when interfaces align")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("assets/cross-gradient-penalty.svg")
print("saved assets/cross-gradient-penalty.svg")

# ---------- GFCM 隶属度 ----------
centers = np.array([1.0, 2.0, 3.0])  # log10 resistivity: 10/100/1000 ohm-m
q = 2.0
def membership(m_i):
    d = np.abs(m_i - centers) + 1e-12
    return 1.0 / np.sum((d[:, None] / d[None, :]) ** (2 / (q - 1)), axis=1)

for rho in [10, 30, 100, 300, 1000]:
    u = membership(np.log10(rho))
    print(f"rho={rho:5d} ohm-m membership={np.round(u, 3)} sum={u.sum():.3f}")

grid = np.linspace(0.7, 3.3, 521)
U = np.array([membership(v) for v in grid])
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for j, lab in enumerate(["10 ohm-m class", "100 ohm-m class", "1000 ohm-m class"]):
    ax.plot(10 ** grid, U[:, j], label=lab)
ax.set_xscale("log"); ax.set_xlabel("resistivity (ohm-m)")
ax.set_ylabel("membership u_ij"); ax.set_title("GFCM membership (q=2)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("assets/gfcm-membership.svg")
print("saved assets/gfcm-membership.svg")
```

![交叉梯度惩罚随梯度夹角的变化（代码生成）](../assets/cross-gradient-penalty.svg)

![GFCM 隶属度随电阻率的变化（代码生成）](../assets/gfcm-membership.svg)

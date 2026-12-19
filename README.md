# 知识笔记

个人学习笔记网站，部署在 GitHub Pages：https://clxgp.github.io/mt-knowledge-notes/

- `notes/math/` LU 分解（从三角方程组到 Crout 公式、选主元与 $LDL^T$）、共轭梯度法（从二次泛函到预条件改进），均为初学者详细版，配代码与图
- `notes/cem/` 七本书（数学物理方程三本、计算电磁学要论、电磁场有限元方法、电磁波时域有限差分方法等）整合精炼的八章系列：PDE 分类与 Maxwell 表述、三类典型方程、分离变量与特殊函数、Green 函数与矩量法、变分与有限元、FDTD、方法对比与混合法、落到大地电磁扩散正演；每章配手算例子、可运行代码与图
- `notes/bayes/` 高斯过程回归（GPML 第 2 章全内容）、电磁贝叶斯反演及基础原理
- `notes/mt/` 论文中 NI-RB 的数学物理原理、解空间降维（SSDR）三维大地电磁反演、扩展傅里叶 DeepONet 与二维跨维贝叶斯大地电磁反演
- `notes/geo/` 《大地电磁电性异常与地质成因理论模型综合判据手册》总览与九章：框架编号、异常与导电机制、岩矿组合、成因模型、成矿体系、钻孔测井、多源鉴别、交叉索引案例查询、14 篇已核验参考文献；判据 CSV 数据表与 BibTeX 在 `assets/mt-handbook/`
- `assets/` 章节配图（SVG），`examples/` 可运行的 Python 实操代码（numpy + matplotlib，中文注释），构建时一并复制到站点
- `build.mjs` 构建脚本：Markdown → HTML，公式用 MathJax 在**构建时预渲染为内嵌 SVG**（Computer Modern 字形），页面不依赖运行时 JS 或字体加载
- 发布方式：构建产物推送到 `gh-pages` 分支，GitHub Pages 从该分支部署

更新：修改源文件后 `npm ci && node build.mjs` 重新构建，把 `dist/` 推送到 `gh-pages`、源文件推送到 `main`。

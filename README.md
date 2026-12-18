# 知识笔记（knowledge-notes）

大地电磁、贝叶斯反演与数学基础的个人学习笔记网站，部署在 GitHub Pages：
https://clxgp.github.io/mt-knowledge-notes/

## 结构

- `notes/math/` 数学基础（矩阵求导、SVD、共轭梯度、LDL^T）
- `notes/bayes/` 概率与贝叶斯（高斯过程回归等）
- `notes/mt/` 大地电磁（NI-RB、时域去噪等）
- `build.mjs` 构建脚本：Markdown → HTML，公式用 MathJax 在**构建时预渲染为内嵌 SVG**（Computer Modern 字形），页面不依赖运行时 JS 或字体加载
- `.github/workflows/pages.yml` 推送到 `main` 后自动构建并部署到 GitHub Pages

## 更新笔记

1. 修改或新增 `notes/<分类>/<slug>.md`（首行 `# 标题`，正文 Markdown + `$...$` / `$$...$$` LaTeX 公式）；
2. 本地预览：`npm ci && node build.mjs`，打开 `dist/index.html`；
3. 提交并推送到 `main`，网站自动更新。

新分类：在 `notes/` 下建目录，并在 `build.mjs` 的 `CATEGORIES` 里加一行。

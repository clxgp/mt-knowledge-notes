# 高斯过程回归笔记

高斯过程回归（GPML 第 2 章全内容）个人学习笔记，部署在 GitHub Pages：
https://clxgp.github.io/mt-knowledge-notes/

- `notes/bayes/gpml-ch2-regression.md` 笔记源文件（Markdown + LaTeX 公式）
- `build.mjs` 构建脚本：Markdown → HTML，公式用 MathJax 在**构建时预渲染为内嵌 SVG**（Computer Modern 字形），页面不依赖运行时 JS 或字体加载
- 发布方式：构建产物推送到 `gh-pages` 分支，GitHub Pages 从该分支部署

更新：修改源文件后 `npm ci && node build.mjs` 重新构建，把 `dist/` 推送到 `gh-pages`、源文件推送到 `main`。

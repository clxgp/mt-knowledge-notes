// Build script: notes/*.md -> dist/*.html
// Formulas are pre-rendered to inline SVG (Computer Modern glyphs) at build
// time, so pages display math with no runtime JS and no web-font loading.
import { readdirSync, readFileSync, writeFileSync, mkdirSync, rmSync, cpSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { marked } from 'marked';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({ packages: AllPackages });
const svg = new SVG({ fontCache: 'local' });
let doc, svgJax;
function resetMathDoc() {
  svgJax = new SVG({ fontCache: 'global' });
  doc = mathjax.document('', { InputJax: new TeX({ packages: AllPackages }), OutputJax: svgJax });
}
resetMathDoc();

function renderMath(src, display) {
  const node = doc.convert(src, { display, em: 16, ex: 8, containerWidth: 800 });
  let html = adaptor.outerHTML(node);
  // Strip MathJax's assistive MathML to keep pages lean; keep the SVG.
  html = html.replace(/<mjx-assistive-mml[\s\S]*?<\/mjx-assistive-mml>/g, '');
  html = html.replace(/ data-(mml-node|mjx-texclass|c)="[^"]*"/g, '');
  return display ? `<div class="math-display">${html}</div>` : html;
}

const CATEGORIES = [
  ['math', '数学基础'],
  ['cem', '数学物理方程与计算电磁学'],
  ['bayes', '概率与贝叶斯'],
  ['mt', '大地电磁'],
  ['geo', '地质解释判据手册'],
];

function parseNote(path) {
  resetMathDoc();
  let md = readFileSync(path, 'utf8');
  const titleMatch = md.match(/^#\s+(.+)$/m);
  const title = titleMatch ? titleMatch[1].trim() : basename(path, '.md');
  md = md.replace(/^#\s+.+$/m, '');
  const maths = [];
  md = md.replace(/\$\$([\s\S]+?)\$\$/g, (_, s) => {
    maths.push(renderMath(s.trim(), true));
    return `\n\n@@MATH${maths.length - 1}@@\n\n`;
  });
  md = md.replace(/\$([^$\n]+?)\$/g, (_, s) => {
    maths.push(renderMath(s.trim(), false));
    return `@@MATH${maths.length - 1}@@`;
  });
  let html = marked.parse(md);
  html = html.replace(/<p>@@MATH(\d+)@@<\/p>/g, (_, i) => maths[+i]);
  html = html.replace(/@@MATH(\d+)@@/g, (_, i) => maths[+i]);
  const cache = adaptor.outerHTML(svgJax.fontCache.getCache());
  html = `<svg style="display:none">${cache}</svg>` + html;
  return { title, html };
}

const notes = [];
for (const [dir, label] of CATEGORIES) {
  const files = readdirSync(join('notes', dir)).filter(f => f.endsWith('.md')).sort();
  for (const f of files) {
    const slug = basename(f, '.md');
    const { title, html } = parseNote(join('notes', dir, f));
    notes.push({ dir, label, slug, title, html, href: `${dir}/${slug}.html` });
  }
}

function nav(activeHref, prefix) {
  let out = `<nav><a class="home" href="${prefix}index.html">知识笔记</a>`;
  for (const [dir, label] of CATEGORIES) {
    out += `<h3>${label}</h3><ul>`;
    for (const n of notes.filter(n => n.dir === dir)) {
      const cls = n.href === activeHref ? ' class="active"' : '';
      out += `<li><a${cls} href="${prefix}${n.href}">${n.title}</a></li>`;
    }
    out += '</ul>';
  }
  return out + '</nav>';
}

const CSS = `
:root{--ink:#1c2733;--muted:#5b6b7a;--accent:#0e6e6e;--bg:#f4f6f8;--card:#fff;--line:#dde4ea}
*{box-sizing:border-box}body{margin:0;font-family:"PingFang SC","Microsoft YaHei","Noto Sans SC",sans-serif;color:var(--ink);background:var(--bg);line-height:1.85}
.layout{display:flex;max-width:1180px;margin:0 auto;gap:28px;padding:28px 20px}
nav{width:250px;flex:none;position:sticky;top:28px;align-self:flex-start;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px}
nav .home{font-size:20px;font-weight:700;color:var(--accent);text-decoration:none}
nav h3{font-size:13px;color:var(--muted);letter-spacing:.12em;margin:20px 0 6px}
nav ul{list-style:none;margin:0;padding:0}nav li{margin:4px 0}
nav li a{color:var(--ink);text-decoration:none;font-size:15px}
nav li a:hover{color:var(--accent)}nav li a.active{color:var(--accent);font-weight:700}
main{flex:1;min-width:0;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:34px 42px}
h1{font-size:27px;line-height:1.4;margin:0 0 18px}h2{font-size:20px;margin:30px 0 10px;color:#123}
blockquote{border-left:4px solid var(--accent);background:#eef6f6;margin:16px 0;padding:10px 18px;border-radius:0 10px 10px 0}
table{border-collapse:collapse;margin:14px 0;display:block;overflow-x:auto;max-width:100%}th,td{border:1px solid var(--line);padding:6px 14px}
.math-display{overflow-x:auto;text-align:center;margin:16px 0;padding:4px 0}
mjx-container[jax="SVG"]{display:inline-block;vertical-align:middle}
.math-display mjx-container[jax="SVG"]{display:block}
code{background:#eef2f5;padding:1px 6px;border-radius:5px;font-size:.92em}
pre{background:#0f1c26;color:#e6eef4;border-radius:10px;padding:16px 18px;overflow-x:auto;line-height:1.6}
pre code{background:none;color:inherit;padding:0;font-size:13.5px}
main img{max-width:100%;height:auto;display:block;margin:14px auto;border:1px solid var(--line);border-radius:10px}
a{color:var(--accent)}
.index-list{list-style:none;padding:0}.index-list li{margin:10px 0;font-size:17px}
.cat{color:var(--muted);font-size:13px;margin-left:8px}
@media(max-width:820px){.layout{flex-direction:column;padding:14px}nav{width:auto;position:static}main{padding:22px 18px}}
`;

function page(title, activeHref, prefix, body) {
  return `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${title} · 知识笔记</title><style>${CSS}</style></head>
<body><div class="layout">${nav(activeHref, prefix)}<main>${body}</main></div></body></html>`;
}

rmSync('dist', { recursive: true, force: true });
mkdirSync('dist', { recursive: true });

const indexBody = `<h1>知识笔记</h1>
<p>LU 分解、共轭梯度法等数学基础；七本书整合精炼的「数学物理方程与计算电磁学」八章系列（PDE 分类与 Maxwell 表述、三类典型方程、分离变量与特殊函数、Green 函数与矩量法、变分与有限元、FDTD、方法对比与混合法、落到大地电磁扩散正演）；高斯过程回归、电磁贝叶斯反演、NI-RB 代理模型，以及 SSDR 三维反演与 EFDO 跨维贝叶斯反演两篇论文的数学原理笔记；以及《大地电磁电性异常与地质成因理论模型综合判据手册》总览与九章（异常与导电机制、岩矿与组合、成因模型、成矿体系、钻孔测井、多源鉴别、交叉索引与已核验参考文献），附 CSV 判据数据表下载。公式在构建时预渲染为矢量字形，打开即是原版 LaTeX 观感。</p>` +
  CATEGORIES.map(([dir, label]) =>
    `<h2>${label}</h2><ul class="index-list">` +
    notes.filter(n => n.dir === dir).map(n => `<li><a href="${n.href}">${n.title}</a></li>`).join('') +
    '</ul>').join('');
writeFileSync('dist/index.html', page('首页', '', '', indexBody));

for (const n of notes) {
  mkdirSync(join('dist', n.dir), { recursive: true });
  writeFileSync(join('dist', n.href), page(n.title, n.href, '../', `<h1>${n.title}</h1>${n.html}`));
}
// Copy figures and downloadable example code next to the pages.
for (const dir of ['assets', 'examples']) {
  if (existsSync(dir)) cpSync(dir, join('dist', dir), { recursive: true });
}
console.log(`Built ${notes.length} notes + index into dist/`);

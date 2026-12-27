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

// Sidebar / index categories, in display order. Directory names stay stable
// so existing page URLs never change when a category label is renamed.
const CATEGORIES = [
  ['math', '方法类'],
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
  // Protect code from math extraction: Python examples contain matplotlib
  // mathtext ($...$) that must stay literal inside code blocks/spans.
  const codes = [];
  const escCode = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  md = md.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, s) => {
    codes.push(`<pre><code>${escCode(s.replace(/\n$/, ''))}</code></pre>`);
    return `\n\n@@CODE${codes.length - 1}@@\n\n`;
  });
  md = md.replace(/`([^`\n]+)`/g, (_, s) => {
    codes.push(`<code>${escCode(s)}</code>`);
    return `@@CODE${codes.length - 1}@@`;
  });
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
  html = html.replace(/<p>@@CODE(\d+)@@<\/p>/g, (_, i) => codes[+i]);
  html = html.replace(/@@CODE(\d+)@@/g, (_, i) => codes[+i]);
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
  // Only the current page's category starts expanded (the first category on
  // the home page); every category can be folded/unfolded via its header.
  // Native <details> keeps folding working even if the helper script below
  // does not run.
  const activeDir = activeHref ? activeHref.split('/')[0] : CATEGORIES[0][0];
  let out = `<nav aria-label="知识笔记目录"><div class="nav-head">` +
    `<a class="home" href="${prefix}index.html">知识笔记</a>` +
    `<div class="nav-tools"><button type="button" data-nav-all="open">全部展开</button>` +
    `<button type="button" data-nav-all="close">全部收起</button></div></div>`;
  for (const [dir, label] of CATEGORIES) {
    const items = notes.filter(n => n.dir === dir);
    const open = dir === activeDir ? ' open' : '';
    out += `<details class="nav-cat" data-cat="${dir}"${open}>` +
      `<summary><span class="nav-cat-label">${label}</span>` +
      `<span class="nav-count">${items.length} 篇</span></summary><ul>`;
    for (const n of items) {
      const cls = n.href === activeHref ? ' class="active"' : '';
      out += `<li><a${cls} href="${prefix}${n.href}">${n.title}</a></li>`;
    }
    out += '</ul></details>';
  }
  return out + '</nav>';
}

// Remembers which categories the reader left expanded (per browser), wires
// the expand-all / collapse-all buttons, and scrolls the directory so the
// current page's entry is visible. The active category always opens.
const NAV_SCRIPT = `<script>(function(){` +
  `var cats=[].slice.call(document.querySelectorAll('details.nav-cat'));` +
  `function save(){try{var s={};cats.forEach(function(d){s[d.dataset.cat]=d.open});` +
  `localStorage.setItem('kn-nav-cats',JSON.stringify(s))}catch(e){}}` +
  `try{var s=JSON.parse(localStorage.getItem('kn-nav-cats')||'{}');` +
  `cats.forEach(function(d){if(d.querySelector('a.active')){d.open=true}` +
  `else if(d.dataset.cat in s){d.open=!!s[d.dataset.cat]}})}catch(e){}` +
  `cats.forEach(function(d){d.addEventListener('toggle',save)});` +
  `document.querySelectorAll('[data-nav-all]').forEach(function(b){` +
  `b.addEventListener('click',function(){var open=b.dataset.navAll==='open';` +
  `cats.forEach(function(d){d.open=open});save()})});` +
  `var nav=document.querySelector('nav'),a=document.querySelector('nav a.active');` +
  `if(nav&&a){nav.scrollTop=Math.max(0,a.offsetTop-nav.clientHeight/2)}})();</script>`;

const CSS = `
:root{--ink:#1c2733;--muted:#5b6b7a;--accent:#0e6e6e;--bg:#f4f6f8;--card:#fff;--line:#dde4ea}
*{box-sizing:border-box}body{margin:0;font-family:"PingFang SC","Microsoft YaHei","Noto Sans SC",sans-serif;color:var(--ink);background:var(--bg);line-height:1.85}
.layout{display:flex;max-width:1180px;margin:0 auto;gap:28px;padding:28px 20px}
nav{width:272px;flex:none;position:sticky;top:28px;align-self:flex-start;max-height:calc(100vh - 56px);overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin;scrollbar-color:#b9c8d2 transparent;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:0 14px 14px}
nav::-webkit-scrollbar{width:8px}
nav::-webkit-scrollbar-track{background:transparent}
nav::-webkit-scrollbar-thumb{background:#c3d0da;border-radius:999px}
nav::-webkit-scrollbar-thumb:hover{background:var(--accent)}
.nav-head{position:sticky;top:0;z-index:1;background:var(--card);padding:16px 4px 12px;border-bottom:1px solid var(--line)}
nav .home{font-size:20px;font-weight:700;color:var(--accent);text-decoration:none}
.nav-tools{display:flex;gap:8px;margin-top:10px}
.nav-tools button{flex:1;font:inherit;font-size:12.5px;color:var(--accent);background:#eef6f6;border:1px solid var(--line);border-radius:8px;padding:4px 0;cursor:pointer}
.nav-tools button:hover{background:#e0efef}
.nav-tools button:focus-visible,.nav-cat summary:focus-visible,.index-cat summary:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.nav-cat{border-bottom:1px solid #edf1f4;padding:3px 0}
.nav-cat summary{display:flex;align-items:center;gap:8px;cursor:pointer;list-style:none;padding:9px 6px;border-radius:8px;font-size:14px;font-weight:700;color:#33505f}
.nav-cat summary::-webkit-details-marker,.index-cat summary::-webkit-details-marker{display:none}
.nav-cat summary:hover{background:#f0f5f7}
.nav-cat-label{flex:1;line-height:1.45}
.nav-count{flex:none;font-size:11.5px;font-weight:600;color:var(--muted);background:#eef2f5;border-radius:999px;padding:1px 8px}
.nav-cat summary::after,.index-cat summary::after{content:"›";flex:none;color:var(--muted);font-size:18px;line-height:1;transition:transform .15s}
.nav-cat[open] summary::after,.index-cat[open] summary::after{transform:rotate(90deg)}
nav ul{list-style:none;margin:0;padding:2px 0 8px}nav li{margin:2px 0}
nav li a{display:block;padding:5px 10px 5px 13px;border-left:3px solid transparent;border-radius:0 8px 8px 0;color:var(--ink);text-decoration:none;font-size:14.5px;line-height:1.55}
nav li a:hover{color:var(--accent);background:#f0f5f7}
nav li a.active{color:var(--accent);font-weight:700;background:#eef6f6;border-left-color:var(--accent)}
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
.index-list{list-style:none;padding:0;margin:4px 0 12px}.index-list li{margin:10px 0;font-size:17px}
.cat{color:var(--muted);font-size:13px;margin-left:8px}
.index-cat{border:1px solid var(--line);border-radius:12px;padding:4px 18px;margin:14px 0}
.index-cat summary{display:flex;align-items:center;gap:10px;cursor:pointer;list-style:none;padding:12px 0;font-size:19px;font-weight:700;color:#123}
.index-cat summary:hover{color:var(--accent)}
.index-cat-label{flex:1;line-height:1.45}
@media(max-width:820px){.layout{flex-direction:column;padding:14px}nav{width:auto;position:static;max-height:52vh}main{padding:22px 18px}}
`;

function page(title, activeHref, prefix, body) {
  return `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${title} · 知识笔记</title><style>${CSS}</style></head>
<body><div class="layout">${nav(activeHref, prefix)}<main>${body}</main></div>${NAV_SCRIPT}</body></html>`;
}

rmSync('dist', { recursive: true, force: true });
mkdirSync('dist', { recursive: true });

const indexBody = `<h1>知识笔记</h1>
<p>笔记按五类分组：<strong>方法类</strong>（LU 分解、共轭梯度法、奇异值分解 SVD、傅里叶神经算子 FNO 四十节）；<strong>数学物理方程与计算电磁学</strong>（七本书整合精炼的八章系列：PDE 分类与 Maxwell 表述、三类典型方程、分离变量与特殊函数、Green 函数与矩量法、变分与有限元、FDTD、方法对比与混合法、落到大地电磁扩散正演）；<strong>概率与贝叶斯</strong>（高斯过程回归、电磁贝叶斯反演）；<strong>大地电磁</strong>（NI-RB 代理模型，SSDR 三维反演与 EFDO 跨维贝叶斯反演的数学原理，快速稳健自助法与交叉梯度/GFCM 约束反演的公式推导章，以及七篇论文精读稿：快速稳健自助法、铜陵约束反演、SVGD 三维贝叶斯反演、阳高重-磁-MT 交叉梯度联合反演、Broken Hill 高阻地壳、新火山省岩浆管道，和 SVGD 与阳高权重交叉梯度深化补充）；<strong>地质解释判据手册</strong>（《大地电磁电性异常与地质成因理论模型综合判据手册》总览与九章，附 CSV 判据数据表下载）。左侧目录可按类展开/收起并独立滚动，展开状态会被记住；公式在构建时预渲染为矢量字形，打开即是原版 LaTeX 观感。</p>` +
  CATEGORIES.map(([dir, label]) => {
    const items = notes.filter(n => n.dir === dir);
    return `<details class="index-cat" open><summary><span class="index-cat-label">${label}</span>` +
      `<span class="nav-count">${items.length} 篇</span></summary><ul class="index-list">` +
      items.map(n => `<li><a href="${n.href}">${n.title}</a></li>`).join('') +
      '</ul></details>';
  }).join('');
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

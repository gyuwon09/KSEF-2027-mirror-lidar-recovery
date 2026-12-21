// Usage: node build.js <input.md> <output.html>
const fs = require('fs');
const path = require('path');
const MarkdownIt = require('markdown-it');
const katex = require('katex');

const [, , inPath, outPath] = process.argv;
let src = fs.readFileSync(inPath, 'utf8');

// 1) Protect math before markdown parsing.
const math = [];
const stash = (tex, display) => {
  math.push({ tex, display });
  return `@@MATH${math.length - 1}@@`;
};
src = src.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => '\n\n' + stash(t.trim(), true) + '\n\n');
src = src.replace(/(?<![\\$])\$([^\s$](?:[^$\n]*?[^\s$])?)\$/g, (_, t) => stash(t, false));

// 2) Markdown -> HTML.
const md = new MarkdownIt({ html: true, typographer: false });
let body = md.render(src);

// 3) Render math with KaTeX (fail loudly on errors).
const errors = [];
body = body.replace(/@@MATH(\d+)@@/g, (_, i) => {
  const { tex, display } = math[+i];
  try {
    return katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: 'ignore' });
  } catch (e) {
    errors.push(`${tex} -> ${e.message}`);
    return `<code>${tex}</code>`;
  }
});
body = body.replace(/<p>(<span class="katex-display">[\s\S]*?<\/span>)<\/p>/g, '$1');
if (errors.length) {
  console.error('KaTeX errors:\n' + errors.join('\n'));
  process.exitCode = 2;
}

const katexCss = 'file:///' + path.resolve(__dirname, 'node_modules/katex/dist/katex.min.css').replace(/\\/g, '/');
const css = fs.readFileSync(path.join(__dirname, 'style.css'), 'utf8');
const html = `<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>연구 설계서</title>
<link rel="stylesheet" href="${katexCss}">
<style>${css}</style>
</head><body>${body}</body></html>`;
fs.writeFileSync(outPath, html, 'utf8');
console.log(`math: ${math.length}, errors: ${errors.length}`);

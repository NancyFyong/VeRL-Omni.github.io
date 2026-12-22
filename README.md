# VeRL-Omni 技术文档与周会归档

[VeRL-Omni](https://github.com/verl-project/verl-omni) 项目的 GitHub Pages 站点，首页采用纯静态 HTML 分类目录（支持 `全部` / `周会汇报` / `工程与 CI` / `训练实践` 筛选与搜索），同时保留 Jekyll 对 `_posts/` 长文博文的构建。

## 目录结构

```
.
├── index.html                                  # 分类归档首页（登记 ENTRIES 即可新增条目）
├── weekly/
│   ├── index.html                              # 跳转到 ../index.html#weekly
│   └── YYYY-MM-DD-<slug>.html                  # 周会独立 HTML 报告（纯静态，双击可开）
├── _posts/                                     # Jekyll 博文正文（Markdown）
│   └── YYYY-MM-DD-<slug>.md
├── assets/
│   └── figures/
│       └── YYYY-MM-DD-<slug>/                  # 每篇博文一个图片目录
│           ├── cover.png                       # 封面图
│           └── ...
└── README.md
```

## 添加新的周会汇报 HTML

1. 在 `weekly/` 下新增纯静态 `YYYY-MM-DD-<slug>.html`（不要加 YAML front matter，确保双击本地文件和 GitHub Pages 都能直接打开）。
2. 在 `index.html` 顶部的 `ENTRIES` 数组里追加一条记录（填写 `date`、`group`、`title`、`href`、`categories`、`summary`、`tags`），保存后首页会自动按年月分组并更新各分类计数。

## 添加新的 Jekyll 博文

1. 在 `_posts/` 下创建 `YYYY-MM-DD-<slug>.md` 并写入 YAML front matter。
2. 在 `assets/figures/YYYY-MM-DD-<slug>/` 下放置封面图与正文引用图片。
3. Markdown 中用绝对路径引用图片：`![alt](/assets/figures/YYYY-MM-DD-<slug>/xxx.png)`。
4. 同步在 `index.html` 的 `ENTRIES` 数组里追加一条记录（设置 `jekyllBuilt: true` 与 `onlineHref`），即可出现在分类首页。

## 本地预览

- **周会 HTML 和分类首页**：直接双击打开 `index.html` 或 `weekly/2026-12-22-module-globals.html`，也可运行 `python3 -m http.server 8000` 浏览。
- **包含 Jekyll 博文的完整站点**：

```bash
bundle install
bundle exec jekyll serve
```

## 相关仓库

- [verl-project/verl-omni](https://github.com/verl-project/verl-omni) — 训练框架
- [verl-project/vllm-omni](https://github.com/verl-project/vllm-omni) — 推理框架

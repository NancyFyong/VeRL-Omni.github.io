# VeRL-Omni Notes

[VeRL-Omni](https://github.com/verl-project/verl-omni) 的 GitHub Pages 站点，放训练实践博文和周会记录。

## 目录结构

```
.
├── index.html                           # 首页（含 Weekly 快捷入口和分类筛选）
├── weekly/
│   ├── index.html                       # Weekly 周会目录页
│   └── YYYY-MM-DD-<slug>.html           # 单期周会页面（纯静态 HTML）
├── _posts/                              # Jekyll 博文（Markdown）
│   └── YYYY-MM-DD-<slug>.md
├── assets/
│   └── figures/
│       └── YYYY-MM-DD-<slug>/
└── README.md
```

## 新增一期周会

1. 在 `weekly/` 下放一个 `YYYY-MM-DD-<slug>.html`（不加 YAML front matter，本地双击和线上都能打开）。
2. 在 `weekly/index.html` 的列表里加上这期条目，并把链接同步到 `index.html` 的顶部 `weekly-banner` 和 `ENTRIES` 数组。

## 新增一篇 Jekyll 博文

1. 在 `_posts/` 下创建 `YYYY-MM-DD-<slug>.md` 并写好 YAML front matter。
2. 图片放在 `assets/figures/YYYY-MM-DD-<slug>/`，正文里用 `/assets/figures/...` 引用。
3. 在 `index.html` 的 `ENTRIES` 数组里补一条记录（设置 `jekyllBuilt: true` 与 `onlineHref`）。

## 本地预览

```bash
python3 -m http.server 8000
```

如需本地预览 Jekyll 博文，运行 `bundle install && bundle exec jekyll serve`。

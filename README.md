# VeRL-Omni Blog

[VeRL-Omni](https://github.com/verl-project/verl-omni) 项目的博客站点，基于 [Jekyll](https://jekyllrb.com/) + GitHub Pages 构建。

## 目录结构

```
.
├── _posts/                                     # 博文正文（Markdown）
│   └── YYYY-MM-DD-<slug>.md
├── assets/
│   └── figures/
│       └── YYYY-MM-DD-<slug>/                  # 每篇博文一个图片目录
│           ├── cover.png                       # 封面图
│           └── ...
└── README.md
```

## 添加新博文

1. 在 `_posts/` 下创建 `YYYY-MM-DD-<slug>.md`。
2. 在文件头写入 YAML front matter：
   ```yaml
   ---
   layout: post
   title: "文章标题"
   author: "作者 / 团队"
   summary: "一句话摘要，用于列表页展示。"
   image: /assets/figures/YYYY-MM-DD-<slug>/cover.png
   tags:
     - tag1
     - tag2
   ---
   ```
3. 在 `assets/figures/YYYY-MM-DD-<slug>/` 下放置封面图与正文引用图片。
4. Markdown 中用绝对路径引用图片：`![alt](/assets/figures/YYYY-MM-DD-<slug>/xxx.png)`。

## 本地预览

```bash
bundle install
bundle exec jekyll serve
```

访问 http://localhost:4000 查看。

## 相关仓库

- [verl-project/verl-omni](https://github.com/verl-project/verl-omni) — 训练框架
- [verl-project/vllm-omni](https://github.com/verl-project/vllm-omni) — 推理框架

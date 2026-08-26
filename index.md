---
layout: default
title: VeRL-Omni Blog
---

# VeRL-Omni Blog

<p class="lead">
Notes, releases and engineering deep-dives from the <a href="https://github.com/verl-project/verl-omni">VeRL-Omni</a> project —
a unified RLHF / RLVR framework for multimodal and diffusion models.
</p>

## Posts

<ul class="post-list">
{% for post in site.posts %}
  <li>
    <span class="post-date">{{ post.date | date: "%Y-%m-%d" }}</span>
    &nbsp;·&nbsp;
    <a href="{{ post.url | relative_url }}">{{ post.title | escape }}</a>
    {% if post.author %} <span class="post-author">— {{ post.author }}</span>{% endif %}
    {% if post.summary %}
    <p class="post-summary">{{ post.summary | escape }}</p>
    {% endif %}
    {% if post.tags and post.tags.size > 0 %}
    <p class="post-tags">
      {% for tag in post.tags %}<code>#{{ tag }}</code> {% endfor %}
    </p>
    {% endif %}
  </li>
{% endfor %}
</ul>

---

## Related repositories

- [verl-project/verl-omni](https://github.com/verl-project/verl-omni) — training framework
- [verl-project/vllm-omni](https://github.com/verl-project/vllm-omni) — inference framework

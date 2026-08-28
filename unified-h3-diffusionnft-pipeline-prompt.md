---
layout: page
title: "MiniMax-H3 × DiffusionNFT 统一流程图绘制 Prompt"
permalink: /prompts/minimax-h3-diffusionnft-unified-pipeline/
---

# MiniMax-H3 × DiffusionNFT 统一流程图绘制 Prompt

下面的 prompt 用于绘制 MiniMax-H3 从条件输入、联合音视频 rollout、reward 评估、DiffusionNFT 前向过程训练到 LoRA 同步回滚策略的统一示意图。它将 T2VA 与 FL2VA 放进同一张图，强调二者的共用链路和 FL2VA 的条件帧差异。

```text
Create a clean, publication-quality technical system diagram for an AI research blog.

Title (Chinese): "MiniMax-H3 联合音视频生成与 DiffusionNFT 在线训练闭环"
Subtitle (Chinese): "T2VA / FL2VA shared rollout, audio-video reward, forward-process direct preference optimization"

Canvas and visual language:
- Wide 16:9 horizontal canvas, white or very light warm-gray background.
- Editorial technical-blog style: restrained, precise, readable, inspired by Chinese AI research community explainers.
- Flat vector shapes, thin navy-gray outlines, subtle shadows only; no 3D, no neon, no gradients, no decorative particles.
- Use a restrained palette: deep navy #17365D for model/training modules, teal #0F766E for rollout/inference, amber #B7791F for reward/evaluation, muted violet #6D5BD0 for condition frames, pale gray #F4F6F8 for data containers.
- Use Chinese labels first and compact English technical terms in parentheses where needed. Typography must be crisp, source-han-sans style, no tiny text.

Diagram layout: one integrated left-to-right loop with three stacked bands.

TOP BAND — Input and rollout (teal):
1. Left input panel titled "训练样本" split into two branches:
   - T2VA branch: "文本 prompt" → "raw token IDs".
   - FL2VA branch: "文本 prompt + 条件关键帧"; show first-frame [0], last-frame [-1], first+last [0,-1].
2. Both branches feed "vLLM-Omni rollout / MiniMax-H3 old policy".
3. Inside the FL2VA branch, show condition-frame latent rows with a lock icon and label "固定，不参与 NFT loss".
4. Rollout block contains: "H3 DiT", "CFG-Free", "t = 1 - sigma", "fused QKV".
5. Rollout output is a joint container labeled "联合输出 (video latent + audio latent)" then "AAC mp4, 24 FPS, 32 kHz".

MIDDLE BAND — Reward and data contract (amber):
6. Split the joint output toward a reward block titled "多模态 Reward Manager":
   - CLAP: "text ↔ audio"
   - ImageBind: "audio ↔ video"
7. The reward block outputs "group-normalized reward → reward_prob".
8. In parallel, an artifact/data container carries: "clean latents", "prompt embedding / token IDs", "train timesteps", "latent_meta", and for FL2VA "frame_indices".
9. Place a small warning callout near the joint output: "audio 必须进入 extra_fields；否则 reward 链路不闭合".

BOTTOM BAND — Actor training and policy refresh (navy):
10. Send clean latents + reward_prob + metadata into "Diffusers / FSDP2 actor".
11. Actor module title: "DiffusionNFT: Online Diffusion Reinforcement with Forward Process".
12. Inside it, draw a concise two-step formula flow:
    "clean x₀ → forward noising → xₜ" then "implicit positive / negative flow-matching objective".
13. Clearly annotate: "仅对生成的 video/audio rows 计算目标"; connect from the FL2VA locked condition rows with a dashed exclusion line.
14. Actor updates "trainable LoRA (default)".
15. A synchronization arrow labeled "LoRA transport: Q/K/V, out, FC1 slices" copies weights into "old rollout policy".
16. Draw a prominent loop arrow from old rollout policy back to the top-band rollout, labeled "next online rollout".

Supporting callouts, placed around the perimeter without clutter:
- "T2VA: text → audio-video"
- "FL2VA: text + first/last frame → audio-video"
- "No reverse-process log-prob storage"
- "Forward-process direct preference objective"
- "T2VA / FL2VA share reward, actor, and LoRA-sync infrastructure"

Hierarchy and accessibility:
- Make the central read order unmistakable: Input → rollout → reward/data → actor → LoRA sync → next rollout.
- Use solid arrows for tensors/data, dotted arrows for configuration/metadata, and a thick loop arrow for old-policy refresh.
- Include a compact legend: teal = rollout, amber = reward, navy = training, violet = fixed conditions.
- Do not show people, robots, stock photos, GPUs, logos, branding, equations beyond x₀ and xₜ, or irrelevant details.
- Deliver as a high-resolution editable vector infographic suitable for a GitHub Pages technical article.
```
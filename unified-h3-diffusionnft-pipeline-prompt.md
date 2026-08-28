---
layout: page
title: "MiniMax-H3 × DiffusionNFT 统一流程图绘制 Prompt"
permalink: /prompts/minimax-h3-diffusionnft-unified-pipeline/
---

# MiniMax-H3 × DiffusionNFT 统一流程图绘制 Prompt

下面的 prompt 用于绘制 MiniMax-H3 从条件输入、联合音视频 rollout、reward 评估、DiffusionNFT 前向过程训练到 old-policy 刷新的统一示意图。它将 T2VA 与 FL2VA 放进同一张图，强调二者共享的是在线 RL 基础设施，而条件输入、task-specific adapter 与 loss mask 仍然不同。该版本已按当前 VeRL-Omni recipe 校正 reward 归一化、条件数据合同与 old-policy 更新语义。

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
5. Split rollout output into two explicitly labeled paths (do not merge these arrows):
   - Training-state path: "clean latents (video + audio)" → Data Contract / Actor.
   - Decoded-sample path: "H3 video/audio decoder → video frames + 32 kHz audio → AAC mp4" → Reward Manager / artifact export.

MIDDLE BAND — Reward and data contract (amber):
6. The decoded-sample path feeds a reward block titled "多模态 Reward Manager":
   - CLAP: "text ↔ audio"
   - ImageBind: "audio ↔ video"
7. The reward block outputs "normalized reward (global std by default) → reward_prob". Do NOT label this as group-normalized reward.
8. In parallel, an artifact/data container carries: "clean latents (including fixed condition rows in FL2VA)", "raw token IDs / text-encoder state", "train timesteps", "latent_meta", and for FL2VA "condition images or condition latents + frame_indices".
9. Place a small warning callout next to the decoded audio path: "audio 必须进入 extra_fields；否则 reward 链路不闭合".

BOTTOM BAND — Actor training and policy refresh (navy):
10. Send clean latents + reward_prob + metadata into "Diffusers / FSDP2 actor".
11. Actor module title: "DiffusionNFT: Online Diffusion Reinforcement with Forward Process".
12. Inside it, draw a concise two-step formula flow:
    "clean x₀ → forward noising → xₜ" then "implicit positive / negative flow-matching objective".
13. Clearly annotate: "仅对非条件 video rows 和全部 audio rows 计算目标"; connect fixed FL2VA condition rows to the objective with a dashed exclusion line.
14. Actor updates "trainable LoRA (default)".
15. Draw a single, unambiguous policy-refresh sequence: "default LoRA" → "scheduled old-policy update" → "old LoRA / rollout policy (k+1)". Label it "delayed_linear_to_0_999; interval = 2 steps" for the current MiniMax-H3 recipe, not a generic hard copy.
16. The update transport label must read "Q/K/V, out, FC1 slices, FC2". Do not omit FC2.
17. Draw one prominent loop arrow from "old rollout policy (k+1)" back to the top-band rollout, labeled "next online rollout". Do not draw separate boxes that both claim to be the old policy without a k / k+1 distinction.

Supporting callouts, placed around the perimeter without clutter:
- "T2VA: text → audio-video"
- "FL2VA: text + first/last frame → audio-video"
- "No reverse-process log-prob storage"
- "Forward-process direct preference objective"
- "T2VA / FL2VA share reward, actor, and LoRA-sync infrastructure; task adapter and condition contract differ"

Hierarchy and accessibility:
- Make the central read order unmistakable: Input → rollout → reward/data → actor → LoRA sync → next rollout.
- Use solid arrows for tensors/data, dotted arrows for configuration/metadata, and a thick loop arrow for old-policy refresh.
- Include a compact legend: teal = rollout, amber = reward, navy = training, violet = fixed conditions.
- Do not show people, robots, stock photos, GPUs, logos, branding, equations beyond x₀ and xₜ, or irrelevant details.
- Deliver as a high-resolution editable vector infographic suitable for a GitHub Pages technical article.
```
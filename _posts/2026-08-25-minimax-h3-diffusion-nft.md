---
layout: post
title: "MiniMax-H3 音视频生成 RL 后训练：基于 VeRL-Omni 的开源实践"
author: "VeRL-Omni Team"
summary: "在 VeRL-Omni 中基于 DiffusionNFT 跑通 MiniMax-H3 的 T2VA 与 FL2VA 在线 RL 训练闭环：链路验证、踩坑记录与快速上手指南。"
image: /assets/figures/2026-08-25-minimax-h3-diffusion-nft/cover.png
redirect_from:
  - /2026/08/25/minimax-h3-diffusion-nft-t2va.html
  - /2026/08/25/minimax-h3-diffusion-nft-t2va/
tags:
  - multimodal
  - rlhf
  - diffusion
  - minimax-h3
  - ecosystem
---

## 引言

MiniMax-H3 是当前开源社区中最受关注的音视频生成模型之一。它是一个通用的全模态生成系统，接收文本、图像、视频、音频等多种输入，直接输出带同步立体声音轨的视频，支持最长 15 秒、最高 2K 分辨率、24 FPS、32 kHz 立体声。在 Artificial Analysis 的 Text-to-Video Arena 榜单上，MiniMax-H3 以 Elo 1227 位列前三，是榜单前列中唯一开放权重的模型；在 2K 分辨率下，每秒生成成本不到主流模型的三分之一。

**H3-Base 权重已经在 Hugging Face 开源（MiniMax H3 Community License），这意味着它不仅可以直接使用，也可以继续训练。** 用 RL 后训练在垂类任务上做微调——例如让广告视频更贴合品牌文案、让游戏 CG 的音画更同步、让特定风格内容更稳定——是一个自然的方向。

但音视频联合生成模型的 RL 后训练，真正的门槛不在算法选择，也不在 reward 设计，而在于确认整条链路是否真的"跑对了"。脚本能启动、loss 有数值、reward 曲线在动，都不构成训练方向正确的证据。**在联合音视频场景下，任何一环静默出错，训练曲线仍然会稳定上升——这是最危险的情况。**

本文记录我们基于 VeRL-Omni，使用 DiffusionNFT 算法跑通 MiniMax-H3 第一条 T2VA（text-to-audio-video）在线 RL 训练闭环的实践过程：vLLM-Omni 负责 rollout 生成音视频，Diffusers / FSDP2 负责 actor 训练，VeRL-Omni 将数据、reward、NFT loss、LoRA old-policy 同步串联为完整链路。

本文的目标不是证明 H3 已被 RL 显著提升多少，**而是证明这类联合音视频模型已经能在 VeRL-Omni 中快速、正确、稳定地走完一条可验证的完整路径。** 路径打通之后，垂类效果是时间问题。

## 一、MiniMax-H3 与 DiffusionNFT

### 1.1 MiniMax-H3：联合音视频生成

MiniMax-H3 生成的不是单独的视频 tensor，而是一组同时包含 video latent 和 audio latent 的联合结果，最终一起解码为带音轨的视频。这一特性决定了 RL 训练的两条基本约束：

- reward 必须同时评估画面和声音，不能只看其中一个模态；
- 训练框架需要保证 audio 与 video 在 rollout、reward、数据落盘、训练 batch 之间不发生任何静默丢失。

H3 的 DiT 主干还有几处与通用约定不同的设计：CFG-Free（推理不使用 negative prompt）、timestep 使用 data fraction（数据分数）而非通用 flow-matching 的 sigma、velocity 符号方向与通用约定相反。这些细节在接入训练框架时会成为隐藏的坑，后文会具体展开。

### 1.2 DiffusionNFT：将最终结果转化为偏好更新

DiffusionNFT 的论文全称是 **DiffusionNFT: Online Diffusion Reinforcement with Forward Process**。它是一种面向 diffusion / flow-matching 模型的在线 RL 方法，不在反向采样链上估计 policy gradient，而是把 reward 信号折入前向扩散过程中的监督式 flow-matching 目标。**rollout 端只保留最终生成的 clean latent、prompt embedding 与训练 timestep；训练端重新执行一次前向加噪，将 reward 转换为 `reward_prob`，使高 reward 样本更接近正向目标，低 reward 样本受到反向约束。**

第一阶段优先接入 DiffusionNFT，是因为 H3 上线时最需要验证三件基础事实：

- vLLM-Omni rollout 是否真的**同时**生成了 video 与 audio；
- CLAP / ImageBind reward 是否真的接收到完整音视频；
- actor 更新后的 LoRA 是否真的同步回下一轮 rollout。

DiffusionNFT 无需在 rollout 端记录每一步 transition 的 log-prob，链路更短，这三件事因此可以被逐一验证清楚。随着 FL2VA 接入，T2VA 和 FL2VA 已共享 rollout、reward、actor 和 LoRA 同步的主干；二者的差异集中在条件帧输入与训练 loss 的掩码范围。

下图将两条任务路径放到同一张图中：上半部分是 T2VA / FL2VA 的条件输入与 H3 rollout，中间是音画 reward 与训练数据合同，下半部分是 DiffusionNFT 的前向过程优化及 old-policy 刷新。读图时需要区分两条数据流：**用于评分的解码视频/音频流向 CLAP 与 ImageBind；用于 actor 更新的 clean latents、timestep 与条件元数据流向 FSDP2。**

![MiniMax-H3 联合音视频生成与 DiffusionNFT 在线训练闭环]({{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/pipeline-generation.png' | relative_url }})

图中展示的是系统分层与主数据流。实现上有两项 recipe 语义需要以正文和启动脚本为准：当前 DiffusionNFT 默认使用**全局标准差 reward 归一化**；`default` 到 `old` 的更新使用 `delayed_linear_to_0_999`、每 2 个 optimizer steps 刷新一次，而不是无条件的硬拷贝。完整的校正项已写入下方实验配置和[统一流程图绘制 Prompt]({{ '/prompts/minimax-h3-diffusionnft-unified-pipeline/' | relative_url }})。

## 二、实验设计：先证明链路，再讨论收益

### 2.1 实验目标：验证什么，不验证什么

本文的实验不是一场追求 benchmark SOTA 的横向比较。第一阶段更基础，也更容易被忽略：**我们要确认 H3 的联合音视频数据、reward 信号和策略更新在同一条在线 RL 链路中没有发生静默错配。**

因此，实验按四个问题组织：

1. **联合输出是否完整？** rollout 返回的 video 和 audio 是否同时进入落盘、reward 和训练数据合同；
2. **reward 是否真的约束音画？** CLAP 是否看到文本与音频，ImageBind 是否看到同一条样本的音频与视频；
3. **更新是否传回采样策略？** actor 侧 LoRA 更新后，old rollout policy 是否按既定 schedule 刷新；
4. **条件帧是否被正确处理？** FL2VA 中输入关键帧必须保持为条件，而不是被 DiffusionNFT 目标重新优化。

这也决定了结果的解读方式：reward 曲线、子 reward、固定样本视频和训练日志需要一起看。任何单一指标上升都不足以证明生成质量整体提升。

### 2.2 两类任务：T2VA 与 FL2VA

| 任务 | 模型输入 | 条件约束 | 训练中被优化的输出 |
| --- | --- | --- | --- |
| **T2VA**（text-to-audio-video） | 文本 prompt | 不使用首帧和 negative prompt；H3 为 CFG-Free | 全部生成的 video / audio rows |
| **FL2VA**（first/last-frame conditioned text-image-to-audio-video） | 文本 prompt + 一张或两张关键帧 | 首帧 `[0]`、尾帧 `[-1]` 或首尾帧 `[0,-1]` | 生成的视频 rows 与 audio rows；条件帧 rows 固定 |

T2VA 用于检查文本、运动和音画语义对齐。FL2VA 则进一步测试模型能否在关键帧约束下补全中间运动与音轨，适合角色一致性、镜头衔接和广告素材延展等任务。

FL2VA rollout 使用 vLLM-Omni 的官方首/尾帧协议。**条件图像对应的 latent rows 保持固定，DiffusionNFT 前向过程目标仅施加在生成的视频与音频 rows。** 这一点直接决定模型是在学习补全，还是在错误地改写给定关键帧。

### 2.3 数据构建：输入可复现，条件图可追溯

T2VA 的数据合同是 prompt-only parquet。转换器读取 `train.txt` / `test.txt`（每行一个 prompt），或 `train.jsonl` / `test.jsonl`（字段名可为 `prompt`、`text` 或 `caption`），写出 `train.parquet` 与 `test.parquet`：

```Bash
python3 examples/diffusionnft_trainer/minimax_h3/prepare_t2va_data.py \
  --input_dir /path/to/raw_prompts \
  --output_dir /path/to/h3_t2va_data
```

FL2VA 使用 DanceGRPO 发布的 ConsisID prompt 列表构造条件图数据。该列表包含 27,815 条英文视频描述；每条 prompt 使用 `seed + index` 生成一张 FLUX.1-dev 参考图，再由同一 index 配对 prompt 和图像。这样做的目的不是给训练增加一层复杂性，而是保证样本中断恢复、训练测试划分和条件帧都可复现。

```Bash
# 1. 固定 seed 生成 FLUX.1-dev 首帧；已存在的图片会被跳过
torchrun --nproc_per_node=8 examples/diffusionnft_trainer/minimax_h3/gen_flux_images.py \
  --prompt_file dancegrpo_consist-id.txt \
  --model_path /path/to/FLUX.1-dev \
  --output_dir data/flux_images \
  --height 400 --width 640

# 2. 按 seed 42 配对图像并划分 train / test JSONL
python3 examples/diffusionnft_trainer/minimax_h3/build_fl2va_jsonl.py \
  --prompt_file dancegrpo_consist-id.txt \
  --image_dir data/flux_images/images \
  --output_dir data/flux_images \
  --test_size 128 --seed 42

# 3. 写出带条件图像 bytes 的 parquet
python3 examples/diffusionnft_trainer/minimax_h3/prepare_fl2va_data.py \
  --input_dir data/flux_images \
  --output_dir data/h3_fl2va \
  --frame_mode first
```

参考数据使用 FLUX.1-dev 在 400x640、30 steps、guidance 3.5 下生成首帧；seed-42 划分后得到 27,687 条训练样本与 128 条测试样本。rollout pipeline 在运行时以 LANCZOS 将条件图缩放至采样尺寸，因此可直接复用这些条件图。

### 2.4 Reward 与训练信号：为什么需要两项 reward

Reward 采用 `MultiVisualRewardManager` 的 weighted sum，由两项组成：

- **CLAP**：评估文本与生成音频的语义对齐，回答“声音是否是 prompt 描述的声音”；
- **ImageBind audio-video**：评估音频与视频是否属于同一场景，回答“这段声音是否属于这段画面”。

只用其中一项都会给模型留下明显的优化空隙：只看 CLAP，画面不受约束；只看 ImageBind，模型可能生成音画一致但与文本无关的内容。**两项联合使用并不等于完整评估生成质量，它只覆盖当前训练最需要守住的文本-音频与音频-视频关系。**

reward 在 DiffusionNFT 中会先被归一化并映射为 `reward_prob`。当前 VeRL-Omni 默认采用全局 reward 标准差归一化，而不是严格的单 prompt group normalization；图示和日志中应避免将两者混为一谈。

### 2.5 可复现训练配置

下表列出当前主分支 recipe 的关键默认值。这里的数字不是“唯一正确”的超参数，而是已经完成端到端验证的一组可复现实验起点。

| 配置项 | T2VA recipe | FL2VA recipe | 说明 |
| --- | --- | --- | --- |
| GPU 数 | 8 | 8 | FSDP2 actor + vLLM-Omni rollout |
| rollout TP | 2 | 4 | FL2VA 采用 TP=4，为 actor-to-rollout 同步留出显存余量 |
| 每 prompt rollout 数 `n` | 16 | 16 | 用于构造 reward 分布 |
| 训练 / 验证分辨率 | 256x384 / 512x768 | 288x448 / 576x928 | FL2VA 边长必须为 32 的倍数 |
| 帧数 | 121 | `NUM_FRAMES=96`，由 pipeline 对齐至 `17n+5` | 24 FPS 下满足 H3 时长约束 |
| rollout / validation steps | 10 / 40 | 10 / 40 | 2–4 steps 仅适合接口 smoke test |
| LoRA | rank 64, alpha 128 | rank 64, alpha 128 | 显式指定可传输 target modules |
| old-policy 更新 | `delayed_linear_to_0_999`，每 2 个 optimizer steps | 同左 | `default` 训练 adapter 按 schedule 刷新 `old` rollout adapter |
| reward | CLAP + ImageBind audio-video | CLAP + ImageBind audio-video | weighted sum；`reward.num_workers=1` 避免多 worker 占满 cuda:0 |

### 2.6 评估协议：曲线、样本与系统合同要同时成立

训练过程记录四类信息：

- **优化统计量**：loss、grad norm、`reward_prob`、reference regularization；
- **reward 分解**：CLAP、ImageBind 与 weighted reward；
- **固定样本对比**：同一 prompt、同一 seed、同一推理配置下，对比 base model 与更新后策略；
- **系统合同检查**：audio 是否以 32 kHz 到达 CLAP / ImageBind，导出的 mp4 是否带 AAC 音轨，LoRA 是否命中 rollout 中实际执行的层。

FL2VA 还需要检查条件帧保持情况：首帧身份是否保留、prompt 场景是否成立、以及完整视频内的时间一致性。当前 FL2VA 集成验证在 8 GPUs、FSDP2 actor、TP=4 下完成：验证 checkpoint 的 core reward mean 为 0.41（CLAP 0.16，ImageBind 0.25），随后 3+ 个训练 steps 中 reward mean 从 0.41 升至 0.51，grad norm 保持在 0.06–0.12。**这说明 FL2VA 链路已跑通，不应被表述为完整的性能 benchmark。**

## 三、快速上手：基于 VeRL-Omni 的 H3 RL 训练流程

H3 能够较为顺利地接入 VeRL-Omni，得益于仓库中几个核心模块的解耦设计：

- **vLLM-Omni 负责生成。** 保留 H3 原生 denoise loop，rollout 仍沿用模型自身的生成逻辑，同时将训练所需的 clean latent、prompt embedding、timestep 与 latent metadata 一并返回。这样做的好处是训练侧无需重新复刻 H3 的采样过程，避免训推不一致。
- **VeRL-Omni 负责训练编排。** rollout 返回的样本交给 reward manager，取得 CLAP / ImageBind 分数后，由 DiffusionNFT 将 group reward 转换为 `reward_prob`；actor 训练完成后，LoRA 权重同步回 old rollout policy。
- **H3 adapter 负责模型专属约定。** 包括 packed latent 中 video 与 audio 段的划分；timestep 从 sigma 到 H3 DiT 格式的转换；velocity 符号如何转回通用 flow-matching loss；Diffusers 的 LoRA 命名如何映射到 vLLM-Omni 的 fused DiT。

**这套划分的价值在于：通用训练循环无需知道 H3 的每一处细节，H3 的特殊逻辑也不散落在 trainer、reward、rollout 各处。** 模型的特殊性收敛在 pipeline adapter 中，reward manager 负责多 reward，vLLM-Omni 负责高吞吐 rollout，VeRL-Omni 负责训练与同步。

### 3.1 T2VA 数据准备

启动前先将 prompt 转为 parquet：

```Bash
python3 examples/diffusionnft_trainer/minimax_h3/prepare_t2va_data.py \
  --input_dir /path/to/raw_prompts \
  --output_dir /path/to/h3_t2va_data
```

### 3.2 启动 T2VA 训练

```Bash
export MODEL_PATH=/path/to/MiniMax-H3
export DATA_DIR=/path/to/h3_t2va_data

NUM_GPUS=8 ROLLOUT_TP=2 ROLLOUT_N=16 INFER_STEPS=10 \
TOTAL_TRAINING_STEPS=1000 OUTPUT_DIR=/path/to/output \
bash examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh
```

`MODEL_PATH` 指向本地 MiniMax-H3 根目录，其中需包含 rollout 使用的 `FL2VA/` 和训练使用的 `transformer/`。默认训练配置为 256x384、121 frames；validation 使用 512x768、121 frames、40 steps。`ROLLOUT_N` 默认为 16，用于对同一条 prompt 采集多条结果，构造组内 reward 差异。

### 3.3 快速开始：启动 FL2VA 训练

FL2VA 使用独立的 image-conditioned rollout adapter 和 agent loop，不能将 T2VA 脚本仅替换数据目录后直接运行。完成 2.2 节的数据转换后，确认 `DATA_DIR` 下已有 `train.parquet` 和 `test.parquet`，并让 `MODEL_PATH` 指向同时包含 `FL2VA/` 与 `transformer/` 的 MiniMax-H3 根目录。

首帧条件训练的最短启动命令如下：

```Bash
export MODEL_PATH=/path/to/MiniMax-H3
export DATA_DIR=/path/to/h3_fl2va

FRAME_INDICES='[0]' \
N_GPUS=8 ROLLOUT_TP=4 ROLLOUT_N=16 INFER_STEPS=10 \
TOTAL_TRAINING_STEPS=1000 OUTPUT_DIR=/path/to/output \
bash examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_fl2va_lora.sh
```

`FRAME_INDICES` 必须与数据转换时的 `frame_mode` 对应：首帧数据使用 `'[0]'`，尾帧数据使用 `'[-1]'`，首尾帧数据使用 `'[0,-1]'`。更换条件模式时只需重新转换 parquet 并传入对应的 `FRAME_INDICES`：

```Bash
# 首尾帧条件：prepare_fl2va_data.py --frame_mode first_last
FRAME_INDICES='[0,-1]' \
MODEL_PATH=/path/to/MiniMax-H3 DATA_DIR=/path/to/h3_fl2va_first_last \
bash examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_fl2va_lora.sh
```

FL2VA 训练采样使用 288x448，验证使用 576x928；采样边长必须是 32 的倍数，否则 H3 pipeline 会静默向下取整。vLLM-Omni 的视频时长约束为 4–15 秒、24 FPS，launcher 的 `NUM_FRAMES=96` 会被对齐到合法的 `17n+5` 边界。训练 rollout 默认 10 个 diffusion steps，validation 使用 40 个；2–4 steps 仅适合验证数据与接口契约，不能作为训练质量判断。

与 T2VA 一样，FL2VA 使用 rank-64 LoRA、CLAP + ImageBind audio-video 多 reward；验证时除了查看 reward，还需检查首帧身份是否保持、prompt 场景是否成立，以及 107 帧内的时间一致性。

### 3.4 关键配置

有两处配置值得展开说明。第一处，rollout 端需要将 NFT 训练所需的状态一并返回：

```Python
rl = {
    "latents_clean": pack_video_audio_rows(video_rows, audio_rows),
    "train_timesteps": train_timesteps,
    "latent_meta": latent_meta,
}
```

T2VA 中，`latents_clean` 是 video rows 与 audio rows 的拼接结果，`latent_meta` 负责在训练端指导拆分。FL2VA 中，这一合同还携带条件帧的分段信息与 `frame_indices`：actor 读取这些元数据后固定 condition rows，仅在非条件视频 rows 和 audio rows 上计算 DiffusionNFT 目标。

第二处，启动脚本中的核心参数：

```Bash
actor_rollout_ref.model.algorithm=diffusion_nft \
actor_rollout_ref.model.model_type=diffusion_nft_model \
algorithm.trainer_type=direct_preference \
algorithm.sample_source=online \
algorithm.old_policy_decay_schedule=delayed_linear_to_0_999 \
algorithm.old_policy_update_interval=2 \
actor_rollout_ref.model.policy_state_adapters='["default","old"]' \
actor_rollout_ref.rollout.name=vllm_omni \
actor_rollout_ref.rollout.agent.default_agent_loop=minimax_h3_diffusion_single_turn_agent \
actor_rollout_ref.model.lora_rank=64 \
actor_rollout_ref.model.lora_alpha=128 \
actor_rollout_ref.model.target_modules="['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']"
```

**最后一行至关重要：H3 不能直接使用 `all-linear` 作为 target modules。** 并非所有训练端 LoRA 都能同步到 rollout 端（例如 fused QKV 就必须显式映射）。adapter 会提前校验 target modules，配置错误时直接 fail closed，避免静默跑飞。

## 四、结果：从曲线回到生成样本

下面的曲线来自 T2VA 在线训练 run。它们首先回答的是“优化信号和系统路径是否正常”，而不是“模型已经在所有任务上优于 base model”。FL2VA 的结果单独作为条件帧链路的集成验证报告。

### 4.1 Train Reward：信号是否能够持续传入 actor

训练端 `critic/rewards/mean` 从约 0.27 稳步上升至 0.4 以上，说明在当前 prompt 分布下，CLAP + ImageBind 的联合信号可以形成可学习的组内偏好。这个指标只能说明 reward model 偏好的方向被优化，不能单独解释为画面美学或长程一致性提升。

![Train reward 曲线]({{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/train-reward.png' | relative_url }})

actor 动态需要与 reward 同时观察。特别是 `grad_norm`、`reward_prob` 和 reference regularization：如果 reward 上升而 grad norm 持续异常、`reward_prob` 饱和或 reference 约束突然失效，曲线仍可能是在错误目标上收敛。

![Actor 训练动态]({{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/actor-training-dynamics.png' | relative_url }})

### 4.2 Eval Reward：拆开看 CLAP 与 ImageBind

验证集上分别记录 CLAP、ImageBind 与 weighted reward。**只有两个子 reward 的变化方向与固定样本视频一致时，combined reward 才有解释价值。** 例如，combined reward 的提升若只来自 CLAP，可能意味着声音更贴近文本，但不能证明音画关系或视觉质量同时改善。

![Eval reward 曲线]({{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/eval-reward.png' | relative_url }})

### 4.3 Time Consumption：瓶颈不只在 actor update

端到端耗时按 rollout、reward、actor update 和 checkpoint 分解。对于联合音视频训练，reward 阶段同时承担音频解码、视频处理以及两个 scorer 的执行；它和 rollout 一样可能成为吞吐瓶颈。因此，优化训练效率时不能只看 actor 的 GPU utilization。

![各阶段耗时]({{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/time-consumption.png' | relative_url }})

### 4.4 FL2VA 集成验证：关键帧条件没有在训练中丢失

FL2VA run 的目的首先是验证条件帧链路。8-GPU、FSDP2 actor、TP=4 的端到端 run 中，恢复 checkpoint 后的 validation core reward mean 为 0.41（CLAP 0.16、ImageBind 0.25）；随后 3+ 个训练 steps 的 reward mean 从 0.41 升至 0.51，grad norm 维持在 0.06–0.12。验证生成中，首帧身份保持、prompt 场景与 107 帧时间一致性均完成了人工检查。

这里需要划清边界：这是一项**集成验证**，证明 FL2VA 的数据、条件 rows、reward、actor 和 LoRA refresh 可以共同工作；它不是一个覆盖多数据集的条件生成性能 benchmark。

### 4.5 视频对比：Base Model vs. DiffusionNFT

reward 曲线只能反映数值层面的整体趋势，最终仍需回到生成结果本身。我们从测试集中挑选四条 prompt，在**相同 seed、相同推理配置**下，分别用 MiniMax-H3 base model 与 DiffusionNFT 微调后的模型生成音视频输出。观察维度集中在三点：

- **motion consistency（运动一致性）**：物体轨迹是否连贯，是否存在抖动或断裂；
- **audio-visual alignment（音画对齐）**：音效发生时机与画面动作是否同步；
- **视觉细节稳定性**：材质、光照、边缘在整段时长内是否保持连贯。

左列为 base model，右列为 DiffusionNFT 微调后的模型；prompt 列保留原始英文，未经改写。

<table class="video-compare">
  <thead>
    <tr>
      <th align="center" width="60">ID</th>
      <th>Prompt</th>
      <th align="center" width="300">MiniMax H3 (base)</th>
      <th align="center" width="300">MiniMax H3 + DiffusionNFT</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">1</td>
      <td>stickman monigote shooting a energy sphere from his hands</td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/01-stickman-energy-sphere-base.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/01-stickman-energy-sphere-nft.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
    </tr>
    <tr>
      <td align="center">2</td>
      <td>a husky dog with sunglasses riding on santas sled</td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/02-husky-santa-sled-base.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/02-husky-santa-sled-nft.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
    </tr>
    <tr>
      <td align="center">3</td>
      <td>minimalist polygonal human skull in green flames with strong movement, uhd</td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/03-skull-green-flames-base.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/03-skull-green-flames-nft.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
    </tr>
    <tr>
      <td align="center">4</td>
      <td>17th century sailing ship making a path through the waves during a storm</td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/04-ship-storm-base.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/04-ship-storm-nft.mp4' | relative_url }}"
               width="280" controls playsinline preload="metadata"></video>
      </td>
    </tr>
  </tbody>
</table>

### 4.6 视频对比：FL2VA 首帧条件下 Base vs. DiffusionNFT

T2VA 只约束文本与音视频的语义关系，FL2VA 还要求模型服从给定的首帧图像——因此对比的重点不再只是"画面好不好看"，而是**在首帧被固定的前提下，模型能否把后续运动与音轨补全得更连贯**。我们从测试集中取两条 prompt，用同一张 FLUX.1-dev 首帧作为条件，在**相同 seed、相同推理配置**下分别用 base model 与 FL2VA DiffusionNFT 微调后的模型续写音视频。

- **首帧一致性**：生成结果是否忠实衔接给定条件图，而不是重绘一张新画面；
- **motion consistency（运动一致性）**：从首帧展开的动作是否连贯，是否存在抖动或漂移；
- **audio-visual alignment（音画对齐）**：滴落、水声等音效的发生时机是否与画面动作同步。

左列为条件首帧，中间两列分别为 base model 与 FL2VA DiffusionNFT 微调后的输出；prompt 列保留原始英文并附中文，未经改写。

<table class="video-compare cond-compare">
  <colgroup>
    <col style="width:6%" />
    <col style="width:16%" />
    <col style="width:30%" />
    <col style="width:24%" />
    <col style="width:24%" />
  </colgroup>
  <thead>
    <tr>
      <th align="center">ID</th>
      <th align="center">条件首帧</th>
      <th class="prompt-cell">Prompt</th>
      <th align="center">MiniMax H3 (base)</th>
      <th align="center">MiniMax H3 + FL2VA DiffusionNFT</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">23</td>
      <td align="center">
        <img src="{{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/fl2va/fl2va-23-bottle-condition.jpg' | relative_url }}" alt="任务 23 条件首帧" />
      </td>
      <td class="prompt-cell"><span class="prompt-en">Shows a close-up of a woman holding a red bottle with a blue substance dripping from it.</span><span class="prompt-zh">一名女子手持红瓶子的特写，蓝色液体正从瓶中滴落。</span></td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/fl2va/fl2va-23-bottle-base.mp4' | relative_url }}"
               width="200" controls playsinline preload="metadata"></video>
      </td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/fl2va/fl2va-23-bottle-nft.mp4' | relative_url }}"
               width="200" controls playsinline preload="metadata"></video>
      </td>
    </tr>
    <tr>
      <td align="center">56</td>
      <td align="center">
        <img src="{{ '/assets/figures/2026-08-25-minimax-h3-diffusion-nft/fl2va/fl2va-56-pool-condition.jpg' | relative_url }}" alt="任务 56 条件首帧" />
      </td>
      <td class="prompt-cell"><span class="prompt-en">Shows a man wearing a white shirt, brown apron, and a white hat standing in a pool filled with water.</span><span class="prompt-zh">一名穿白衬衫、棕色围裙、戴白帽的男子站在装满水的池子里。</span></td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/fl2va/fl2va-56-pool-base.mp4' | relative_url }}"
               width="200" controls playsinline preload="metadata"></video>
      </td>
      <td align="center">
        <video src="{{ '/assets/videos/2026-08-25-minimax-h3-diffusion-nft/fl2va/fl2va-56-pool-nft.mp4' | relative_url }}"
               width="200" controls playsinline preload="metadata"></video>
      </td>
    </tr>
  </tbody>
</table>

需要说明的是，这里展示的是 FL2VA 集成验证阶段的定性对比，样本量有限，用于说明条件帧链路与后训练更新确实在生成结果上产生了可见差异，而不作为条件生成质量的完整 benchmark。

## 五、经验总结

前面的章节按"设计—上手—结果"的顺序展开，但真正花掉最多时间的，其实是两类不写进流程也能"跑起来"的问题：一类是接入 H3 时那些不 crash 的静默错误，一类是强 base model 在 RL 下暴露出的 reward hacking 倾向。这一节先把这两类经验集中起来，再回到全文的结论。

### 5.1 接入与训练：静默错误比 crash 更危险，强 base model 更易 reward hacking

接入 H3 的过程中，最危险的错误不是导致 crash 的错误，**而是"能跑起来但跑错了"的错误**——loss 有数值、曲线在动，但梯度方向反向，或者更新的权重根本没有生效。我们在以下环节逐一做了排查：

| 阶段 | 表面现象 | 实际问题 | 解决方法 |
| --- | --- | --- | --- |
| 接训练 adapter | loss 能算 | H3 timestep / velocity 和通用 flow-matching 约定相反 | 使用 `t = 1 - sigma`，统一 velocity 符号 |
| 接 rollout adapter | 能生成音视频 | 训练端和 rollout 端权重布局不同 | 捕获 clean latents，完成 fused DiT 映射 |
| 同步 LoRA | adapter 注册成功 | vLLM fused QKV / MLP 没有真正命中 | 显式映射 Q/K/V、out、FC1 slices 与 FC2 |
| 跑 TP=2 / TP=4 | 单卡路径正常 | FC1 LoRA 在 TP 切片下被跳过，FL2VA TP=2 显存不足 | 拆分 FC1 子 LoRA；FL2VA recipe 默认 TP=4 |
| 接 prompt | 文本能传入 | decode 再 tokenize 可能让 prompt 漂移 | 使用 H3 raw-text AgentLoop，错误路径 fail closed |
| 接 audio reward | 总 reward 有数 | audio 可能没有进入 CLAP / ImageBind | 拆开 joint output，转发 audio 至 `extra_fields`，导出 AAC mp4 |

其中三条经验尤其重要。

**第一，timestep 约定错误不会 crash。** H3 DiT 使用 data fraction，训练端若直接按通用 sigma 传入，loss 仍可计算，但梯度方向可能相反。这类错误没有报错，只能逐点核对公式和 scheduler 约定。

**第二，LoRA 注册成功不等于 rollout 中生效。** 训练端 Diffusers 看到的是 `to_q / to_k / to_v`，vLLM-Omni 中的 H3 DiT 则是 fused QKV。缺少映射时，adapter 能正常注册，但实际命中层数为 0——下一轮 rollout 仍是 base model 的行为。

**第三，audio 最容易在链路中段静默丢失。** 许多 diffusion / video 训练框架默认只处理 video tensor，而 H3 输出是 `(video, audio)` 联合结果，需要一路拆包、转发、评分、导出。**只有当 audio 以 32 kHz 到达 CLAP / ImageBind、mp4 挂上 AAC 音轨之后，reward 链路才算真正闭合。**

链路跑通之后，下一个问题来自模型本身。本次实验中一个值得关注的观察是：**MiniMax-H3 本身非常适合作为后训练的 base model。** 它的音视频联合生成能力已经足够强，初始 rollout 质量并不会完全不可用；同时模型对 LoRA 更新也较为敏感，短步数训练即可观察到 reward 与生成分布的变化。这两点对 RL 都至关重要——base model 过弱时，reward 大部分时间只在惩罚无效样本；base model 更新不敏感时，训练更新又难以传导至下一轮 rollout。

**这一优势也意味着 H3 更容易、更快出现 reward hacking。** 在音视频任务中，reward 通常只能覆盖部分维度——text-audio、audio-video 对齐——而画面美学、动作自然性、音频质量、语义细节以及长时间一致性尚未被纳入。模型一旦发现某个 scorer 的偏好，就可能优先优化易得分的维度，而非整体生成质量。

因此不能仅凭 weighted reward 上升就得出结论：必须将 CLAP、ImageBind 等子 reward 拆开单独观察，并配合固定 prompt 的视频对比与人工审查。**对 H3 而言，reward 设计的重点不是"堆叠更多 scorer"，而是约束一个已经很强的模型不去寻找捷径。**

### 5.2 总结

回到开头的问题：给 H3 这样的联合音视频模型做 RL 后训练，最难的是确认每一环都跑对了。本次工作事实上回答了三个问题：

1. **RL 训练信号从哪里来？** DiffusionNFT（*Online Diffusion Reinforcement with Forward Process*）将联合音视频生成的偏好优化，转化为基于最终 clean latent 与 `reward_prob` 的前向过程约束，避免在 rollout 端复现整条去噪轨迹。
2. **FL2VA 如何纳入同一套训练主干？** 通过首/尾帧条件协议固定 condition rows，只对生成的视频与音频 rows 计算 DiffusionNFT 目标；T2VA 和 FL2VA 因而可共享 reward、actor 与 LoRA 同步基础设施。
3. **接入时哪些错误最危险？** 不是 crash，而是不 crash 的静默错误——timestep 约定反向、LoRA 注册成功却命中 0 层、audio 在链路中段悄悄丢失。
4. **如何确认训练方向正确？** train / eval reward 之外，将 CLAP、ImageBind 子 reward 拆开单独观察，配合固定样本对比，警惕 reward hacking。

**对强 base model 而言，RL 后训练的第一步不是"提升了多少"，而是"每一步都可信"。** 链路可信之后，垂类场景的收益只是时间问题。

这条路径已经全部开源，欢迎从下面的入口复现。

## 参考入口

- [DiffusionNFT 论文：*Online Diffusion Reinforcement with Forward Process*](https://arxiv.org/abs/2509.16117)
- [PR #383：MiniMax H3 DiffusionNFT T2VA training](https://github.com/verl-project/verl-omni/pull/383)
- [PR #401：MiniMax H3 FL2VA DiffusionNFT](https://github.com/verl-project/verl-omni/pull/401)
- [MiniMax-H3 T2VA/FL2VA recipe](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/minimax_h3/README.md)
- [H3 T2VA launch script](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh)
- [H3 FL2VA launch script](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_fl2va_lora.sh)
- [MiniMax-H3 Model](https://huggingface.co/MiniMaxAI/MiniMax-H3)

> (Note: May contain AI-generated content)

# PlasticMem: Adding Temporal Reasoning to Diffusions for Consistent Long Video Generation

## Abstract
Scaling video generation from short to long durations has attracted growing attention as a means to democratize high-quality video creation. The central challenge lies in long-term consistency, which requires stable rollout over extended horizons and accurate visual memory of previously generated elements. However, the scarcity of high-quality long video data remains a fundamental bottleneck, forcing prior methods to rely on suboptimal synthetic data that either limits dynamic range and visual memory or suffers from a large simulation-to-reality gap. To address this, we explore a new generation paradigm, Temporal Reasoning-based Rendering (TRR), which better exploits existing short video data for consistent long video generation. Under TRR, we propose PlasticMem, which plans contents to generate from scripts, then reasons about and independently renders every action based on planning to form a consistent long video. Benchmark results show that PlasticMem, trained on short videos, achieves stable long-horizon generation and visual memory at minute scale.

![](figures/teaser_01.png)

## 1. Introduction
Video generation has drawn increasing attention as a way to democratize high-quality video creation (Zhang et al., 2025a; HaCohen et al., 2024), allowing creators to focus on expression rather than production overhead. Despite recent progress in text- or image-conditioned generation (TI2V) (Wan et al., 2025; Gao et al., 2025), current methods are largely limited to short video clips, which remain insufficient for visual storytelling (Chen et al., 2025a; Yu et al., 2025b). Scaling from short to long videos is mainly constrained by long-term consistency: maintaining stable under long-term simulation with large visual changes (i.e., Stable Rollout) and preserving recurring elements across distant temporal segments (i.e., Visual Memory). Crucially, these challenges are intertwined, as repeated recall of past content during long-horizon generation induces error accumulation, leading to gradual drift, which substantially complicates consistent long video generation.

Ensuring long-term consistency remains difficult largely due to the lack of high-quality long video data with long durations and recurring elements (e.g., subject recall or scene revisit). To mitigate this data scarcity, existing methods primarily rely on synthetic data including generated and rendered videos (Cui et al., 2025; Yu et al., 2025a).

Instead of relying on suboptimal synthetic data, we explore a new generation paradigm that better exploits existing short-video data for consistent long video generation. Inspired by reasoning paradigms in texts (Hurst et al., 2024), where complex tasks are solved via planning and decomposition, we propose Temporal Reasoning-based Rendering (TRR). TRR decouples video generation as visual content reasoning and independent rendering steps, and thus learns each from abundant short video data, enabling stable rollout and visual memory with improved data efficiency of existing short video data.

![](figures/motivation_v2_01.png)

## 2. Related Works
### Autoregressive video diffusion models
A central thread in long video generation bridges autoregressive (AR) and diffusion models, inducing autoregressive generation by conditioning noisier future frames on cleaner past frames, as in FIFO-Diffusion (Kim et al., 2024) and Diffusion Forcing (Chen et al., 2024). This paradigm enables efficient streaming generation and has been scaled by methods such as CausVid (Yin et al., 2025), MAGI-1 (Teng et al., 2025), SkyReels-V2 (Chen et al., 2025a), and StreamDiT (Kodaira et al., 2025). The second paradigm integrates AR and diffusion more explicitly via next-frame diffusion with anti-drifting mechanisms for stable rollouts, exemplified by self-forcing (Huang et al., 2025a) and its extensions (Cui et al., 2025; Yang et al., 2025a; Liu et al., 2025). These methods rely on segment-wise distribution-matching distillation (Yin et al., 2024b;a) and thus do not explicitly model long-term dependency for visual memory. In contrast, we propose a simpler paradigm that jointly supports memory and stable rollouts by shifting the implementation of long-term consistency from conditioning on degraded past frames to reasoning over stable visual anchors.

### Visual Memory in video Generation
Long-form video storytelling often requires scene revisits and subject recall, making visual memory critical for long-term consistency (Cai et al., 2025; Ji et al., 2025). Existing approaches mainly fall into retrieval- and compression-based paradigms. Retrieval-based methods maintain consistency by looking up past content during generation, such as FoV-based history retrieval in WorldMem (Xiao et al., 2025) and Context-as-Memory (Yu et al., 2025a), sparse context selection in Mixture-of-Contexts (Cai et al., 2025), and prompt-indexed retrieval in MemFlow (Ji et al., 2025). Compression-based methods instead summarize unbounded histories into compact representations, including explicit 3D scene compression (Ren et al., 2025; Li et al., 2025), test-time parameter encoding (Dalal et al., 2025; Zhang et al., 2025b), token budget allocation (Zhang et al., 2025a; Gu et al., 2025), and fixed-size hidden states (Yu et al., 2025b; Savov et al., 2025). However, both paradigms rely on high-quality long video data and perform better in simulation videos than on real videos, where samples with recurring elements are sparse. In contrast, we rethink visual memory by reversing the order of generation and memory: instead of retrieving or compressing long histories, we first generate compact, text-aligned reasoning frames to specify contents to generate, and condition autoregressive rendering on them, enabling consistent long video generation from short-video data.

## 3. Preliminaries
### 3.1. Video Generation
Given a user-provided prompts c = {c_txt, c_img} containing a story script c_txt, optionally the first frame image condition c_img, our goal is to generate a consistent long video x = {x_i}^F_{i=1} of a specified frame number F that intelligently allocates appropriate duration to each action in the script and completes the story.

The standard practice for video generation models (Wan et al., 2025; HaCohen et al., 2024) is to compress video frames x into latent frames z = {z_j}^N_{j=1} with Variational AutoEncoder (VAE) and model generation using diffusion models (Ho et al., 2020). Standard training and sampling follows the Flow Matching framework (Lipman et al., 2023). During training and inference, each noisy latent frame is flattened into a sequence of latent tokens and processed with a Diffusion Transformer (DiT) denoising network (Peebles & Xie, 2022).

### 3.2. Diffusion Forcing
To enable streaming video generation, we adopt Diffusion Forcing (DF) (Chen et al., 2024; Kodaira et al., 2025), which combines the autoregressive and diffusion models. Unlike conventional video diffusion models apply the same noise level to all frames in a video and denoise them synchronously, DF assigns different noise levels t = [t_1, ..., t_N] to different frames and denoises earlier frames faster. This noise-level difference naturally induces autoregressive modeling in video diffusion, where noisier future frames condition on less noisy past frames.

## 4. Method
### 4.1. Temporal Reasoning-based Rendering
Existing paradigms for long video generation are largely centered on modeling history for complete long video contexts, which generate the future by conditioning on an unbounded past, and inherently rely on large-scale long-video data with similarly unbounded histories to achieve training–inference consistency and strong performance. However, such long-video data are scarce and often lie in the long tail of the data distribution.

Beyond seeking additional sources of long-video data (e.g., synthetic videos), we explore a fundamentally different generative modeling paradigm that instead fully leverages the existing abundant short-video data. Specifically, we decompose and model long videos under a conditional independence assumption, where z_r is latent frames as latent variables that abstract the global dependencies underlying the rendered video, such as visual references which describe the character and environment that supports consistent simulation.

This reasoning-based rendering paradigm mirrors human creation: creators first establish a coherent world through concept art (e.g., character references, backgrounds, and storyboards), and then produce each clip independently, without repeatedly revisiting or memorizing how previous segments were rendered (Tang et al., 2025). Notably, removing explicit long-history dependence allows training solely on short videos, improving data efficiency of existing data to enable consistent long-video generation.

![](figures/framework_v3_01.png)

### 4.2. Plastic Memory
In this section, we present a concrete TRR model, PlasticMem (as shown in Fig. 3), and detail efficient parameterization methods for both p(z_i | z_{i-1:i-K}, z_r) and p(z_r | c).

Video foundation models (VFMs) already map scripts to visual content, implying an implicit ability to reason about what should be generated from text. However, in existing models, such reasoning is tightly coupled with short-horizon rendering and thus limited in temporal scope. We explicitly decouple reasoning from rendering by shifting the generation target from rendered videos to intermediate, rendering-agnostic reasoning frames z_r, which compactly describe the underlying world via sparse snapshots of stages and actors.

After decoupling reasoning from video rendering, rendering textual dynamics becomes Markovian. We therefore adopt sliding-window Diffusion Forcing (Kodaira et al., 2025) for streaming long video generation.

We prepend N1 reasoning frames at the start of the denoising window, using a chain-of-frames temporal reasoning approach to guide the model in generating the correct content for the current window based on the storyboard script. To improve temporal continuity across sliding-window steps, we additionally concatenate the last N2 fully denoised frames to the beginning of the current denoising window as local contexts.

Thanks to the Diffusion Forcing framework’s compatibility with different types of context and noise schedules (including standard flow matching), we can jointly fine-tuning one VFM with T2R, R4R, and TI2V tasks, enabling knowledge and capability (e.g., text-following) transfer across tasks, leading to mutual gains and practical simplicity.

### 4.3. PlasticRoPE
To distinguish different token types, support unified in-context multi-task training, and enable effective temporal reasoning, we introduce PlasticRoPE, a Temporal RoPE strategy built on 3D Rotary Positional Embedding (3D RoPE) (Gao et al., 2025). The core idea is to partition the temporal axis into disjoint regions and assign different token types to fixed, non-overlapping temporal indices.

We redefine the temporal positional index τ in 3D RoPE via a type-aware mapping τ = f_type(i), where i denotes the original frame index and f_type(·) maps different token types to predefined temporal regions.

## 5. Experiments
### 5.1. Experimental Setups
In this section, we conduct both qualitative and quantitative experiments for consistent long video generation, including visual memory evaluation and comparison with the state-of-the-art (SOTA) methods. We compare our method against baselines from both stable rollout approaches and visual memory methods with context selection or compression.

We construct the consistent long video benchmark based on the switch-prompt dataset from LongLive (Yang et al., 2025a). These prompts are further modified and expanded using LLMs to include larger-scale motions and camera movements, requiring visual recall of previously generated elements for more effective evaluation of visual memory. We train our model using short video data collected from the internet, with an average duration of approximately 5 seconds.

### 5.2. Performance Comparison of Visual Memory
Visual memory is critical for consistent long video generation, requiring models to accurately recall previously generated content. We evaluate memory by prompting large-scale back-and-forth motions involving both camera and subject movements, which stress prompt following and motion generation of the base video foundation model.

To enable a direct comparison, we implement PlasticMem and two long-context baselines on the same StreamDiT backbone, trained with identical data and settings. Specifically, for the context compression method, we follow MALT, which recursively compresses history into a fixed-size memory vector via cross-attention. For the context selection method, we follow MemFlow, MemFlow selects relevant past frames based on text-frame correlation for in-context conditioning.

As shown in Fig. 4, PlasticMem consistently recalls past content and maintains stable long-term rendering, whereas the baselines fail to fully reproduce the correct visual elements.

![](figures/qualitative_memory_01.png)

### 5.3. Consistent Long Video Generation
To evaluate consistent long video generation, we perform a system-level comparison against multiple state-of-the-art methods using both qualitative and quantitative experiments. Qualitatively, we assess whether models can retain newly introduced interactive elements.

The results (Fig. 5) show that PlasticMem can maintain accurate visual memory for interactive objects and supports stable rollouts of up to 60 seconds.

![](figures/qualitative_SOTA_01.png)

Table 2 provides quantitative results on the designed benchmark.

| Method | Text Alignment ↑ | Consistency ↑ (Background) | Consistency ↑ (Subject) | Temporal ↑ (Smoothness) | Temporal ↑ (Dynamic Degree) | Temporal ↑ (Flickering) | Frames ↑ (Image Quality) | Frames ↑ (Aesthetic Quality) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Self-Forcing | 21.58 | 94.05 | 94.77 | 99.18 | 35.89 | 98.58 | 73.24 | 58.79 |
| Rolling-Forcing | 23.75 | 94.72 | 95.88 | 98.85 | 56.41 | 97.91 | 73.32 | 57.57 |
| LongLive | 24.89 | 96.19 | 97.07 | 99.17 | 30.65 | 98.53 | 72.80 | 60.38 |
| MemFlow | 24.36 | 95.37 | 96.26 | 99.15 | 33.33 | 98.57 | 72.64 | 59.16 |
| FramePack | 21.79 | 96.29 | 96.85 | 99.60 | 17.95 | 99.33 | 73.16 | 61.11 |
| StreamDiT | 23.72 | 94.35 | 93.38 | 99.12 | 56.41 | 98.33 | 70.97 | 59.85 |
| PlasticMem | 25.54 | 96.57 | 97.37 | 99.24 | 30.77 | 98.68 | 74.41 | 61.13 |

### 5.4. Ablation Study
To illustrate the effect of TRR and PlasticRoPE in PlasticMem, we compare it with the base StreamDiT model and a version without PlasticRoPE using the standard 3D RoPE, where frames are indexed sequentially from 0.

The results show that removing TRR (Fig. 2) significantly reduces the model’s memory ability, while removing PlasticRoPE (Fig. 6) makes the model overly reliant on nearby local context frames, leading to drift, although it can sometimes be corrected in subsequent generation, indicating the conditional independence of short video segments.

We also provide additional videos in diverse styles (Fig. 6 and Fig. 7) to demonstrate the generality of our method.

![](figures/ablation_01.png)

![](figures/more_cases_01.png)

## 6. Conclusion
We propose Temporal Reasoning-based Rendering framework for consistent long video generation. It decomposes long video generation into reasoning about the underlying visual world and a sequence of independent short-video rendering steps, enabling training with only short-video data.

We further introduce our framework implementation, PlasticMem, which decouples temporal reasoning from rendering in video foundation models and explicitly strengthens their temporal reasoning. PlasticMem supports efficient unified in-context training of temporal reasoning and dynamic rendering with PlasticRoPE.

A remaining limitation is the design space of underlying world description formats is not fully explored, which we leave for future work.


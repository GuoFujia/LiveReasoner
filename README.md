# LiveReasoner: Enhancing Interpretable Livestock Behavior Analysis via Graph-Guided Preference Alignment

> **Paper:** *LiveReasoner: Enhancing Interpretable Livestock Behavior Analysis via Graph-Guided Preference Alignment*  
> **Status:** Manuscript under review.  
> **Dataset release:** The **FLBE-Cow test set** is now available via [Baidu Netdisk](https://pan.baidu.com/s/1UwFOgqDLPVh72gmNTiWxcQ?pwd=4uhi). Extraction code: **`4uhi`**.

## Overview

**LiveReasoner** is a graph-guided preference alignment framework for interpretable livestock behavior analysis. It improves not only behavior recognition, but also the generation of fine-grained, visually grounded and behavior-consistent explanations.

The framework addresses common reasoning failures in multimodal large language models (MLLMs), including hallucinated entities, mis-grounded relations, incomplete behavioral grounding and misleading explanations. It uses complementary **behavior scene graphs** and **behavior logic graphs** to construct reasoning preferences, then adapts existing MLLMs through **supervised fine-tuning (SFT)** followed by **Direct Preference Optimization (DPO)**.

Experiments cover **pig, chicken, sheep and cow**, using five backbones: **Qwen3.5-VL-2B, Qwen2.5-VL-3B, Qwen3-VL-2B, LLaVA-1.5-7B and InternVL3-2B**.

![Simplified overview of LiveReasoner](figs/framework.png)

*Simplified schematic of the method; see the manuscript for the detailed framework.*

## Method

### 1. Behavior graph generation

A reference multimodal model, such as GPT-5, constructs two complementary representations:

- **Behavior scene graph:** captures observable entities, attributes, postures, body-part states and interactions as visual relational triples. The target behavior guides attention to relevant cues but is not inserted directly as a behavior statement.
- **Behavior logic graph:** organizes scene-graph cues into behavior-level facts and explicitly represents how those facts **support the target behavior** or **exclude visually similar alternatives**.

### 2. Graph-guided reasoning preferences

Positive reasoning chains explain how graph-grounded facts support the target behavior and rule out alternatives. Five controlled perturbations create fluent but behavior-inconsistent negative chains:

| Perturbation | Reasoning error it simulates |
|:--|:--|
| **Delete** | Omits a supporting or excluding reasoning step. |
| **Swap** | Disrupts the correspondence between visual facts and their explanatory roles. |
| **Inject** | Adds plausible but unsupported evidence from another training sample. |
| **Relation Flip** | Reverses a fact's supporting or excluding implication. |
| **Behavior Replacement** | Associates the evidence with an incorrect behavior of the same species. |

### 3. Two-stage preference alignment

1. **SFT:** adapts the MLLM to livestock scenes, behavior categories and explanation supervision in FLBE.
2. **DPO:** trains the model to prefer graph-consistent reasoning over the corresponding perturbed reasoning, using the SFT model as the reference policy.

**Logic graphs and ground-truth behavior labels are used only for offline preference-pair construction; they are not supplied as conditioning inputs to the policy model.** The policy is conditioned on the image and behavior-analysis question.

## FLBE Dataset

The **Fine-grained Livestock Behavior Explanation (FLBE)** dataset contains **167,278 image-level samples** across four livestock species. Each sample associates a livestock image with behavior annotations and a fine-grained explanation grounded in visible evidence.

### Full benchmark statistics

| Subset | Training samples | Test samples | Total samples | Behavior categories |
|:--|--:|--:|--:|--:|
| FLBE-Pig | 49,211 | 5,954 | 55,165 | 7 |
| FLBE-Cow | 58,224 | 4,200 | 62,424 | 7 |
| FLBE-Sheep | 13,075 | 1,380 | 14,455 | 5 |
| FLBE-Chicken | 31,350 | 3,884 | 35,234 | 8 |
| **Total** | **151,860** | **15,418** | **167,278** | — |

These are statistics for the full benchmark described in the manuscript, **not the scope of the current public download**. Semantically related or sparsely represented behaviors are consolidated into an **Others** category where applicable.

### Current public release: FLBE-Cow test set

**Only the cow test set is currently released.** The FLBE-Cow training set and the pig, sheep and chicken subsets are not included in this release.

| Item | Details |
|:--|:--|
| Released subset | FLBE-Cow test set |
| Test split size reported in the paper | 4,200 image-level samples |
| Archive | `FLBE_Cow_Test_20261231_145707.zip` |
| Download | [Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1UwFOgqDLPVh72gmNTiWxcQ?pwd=4uhi) |
| Extraction code / 提取码 | **`4uhi`** |

The seven cow behavior categories are **standing, lying, feeding, ruminating, grooming, drinking and walking**.

### Dataset construction and annotation quality

FLBE integrates public livestock behavior datasets and a limited number of images from public web sources. For video-based sources, the original videos are split into training and test sets **before frame extraction**, so frames from the same video stay within one split.

Explanation annotations are constructed through three stages:

1. **Ethogram collection:** organize species-specific behavior cues, visual evidence, definitions and negative delimiters.
2. **Explanation generation:** condition GPT-5 on the image, species, behavior label and corresponding ethogram to generate candidate explanations.
3. **Explanation screening and review:** use another MLLM, such as Qwen-VL, to evaluate visual and semantic consistency and select the final annotation.

For reference-annotation quality, **five independent annotators** assess **300 samples per species**, totaling **1,200 samples**. The paper reports:

| Annotation measure | Result | Fleiss' kappa |
|:--|--:|--:|
| Visual grounding accuracy | 92.58% | 0.682 |
| Explanation sufficiency rate | 90.50% | 0.715 |

The original visual data retain their respective source licenses and attribution requirements.

## Experimental Results

**Explanation quality is the primary evaluation target**; behavior recognition is evaluated as a secondary task. The paper compares five adapted open-source backbones with their pretrained counterparts and also reports comparisons with **GPT-5, Gemini 3.1 Pro and Qwen2.5-VL-32B**.

### Explanation quality

BART-based **NLI Score** measures semantic consistency between generated and reference explanations. Higher is better. **+ LiveReasoner** denotes the corresponding backbone adapted with the proposed framework.

| Model | FLBE-Pig | FLBE-Chicken | FLBE-Sheep | FLBE-Cow |
|:--|--:|--:|--:|--:|
| Qwen3.5-VL-2B | 49.85 | 34.63 | 43.75 | 39.81 |
| **Qwen3.5-VL-2B + LiveReasoner** | **58.73** | **47.81** | **53.05** | **56.27** |
| Qwen2.5-VL-3B | 44.36 | 28.15 | 33.86 | 32.70 |
| **Qwen2.5-VL-3B + LiveReasoner** | **53.46** | **42.18** | **50.33** | **51.92** |
| Qwen3-VL-2B | 49.01 | 32.38 | 39.02 | 38.63 |
| **Qwen3-VL-2B + LiveReasoner** | **54.78** | **45.37** | **51.48** | **54.32** |
| LLaVA-1.5-7B | 47.20 | 5.52 | 20.60 | 19.49 |
| **LLaVA-1.5-7B + LiveReasoner** | **57.83** | **39.45** | **46.88** | **54.21** |
| InternVL3-2B | 42.20 | 21.87 | 30.60 | 32.49 |
| **InternVL3-2B + LiveReasoner** | **59.18** | **43.33** | **49.71** | **54.03** |

The paper additionally evaluates explanation quality through **GPT-5 Rating** and human assessments. An independent **Gemini 3.1 Pro** evaluation, using the same criteria, supports the consistency of the observed improvements across evaluators.

### Behavior recognition

Each cell below reports **Acc / Macro-F1 (%)**. Acc is **intersection-based accuracy**: a sample is counted as correct when the predicted and ground-truth behavior sets share at least one label. Macro-F1 is the unweighted mean of per-category F1 scores.

| Model | FLBE-Pig | FLBE-Chicken | FLBE-Sheep | FLBE-Cow |
|:--|--:|--:|--:|--:|
| Qwen3.5-VL-2B | 58.73 / 35.71 | 40.71 / 26.84 | 48.39 / 34.92 | 71.65 / 49.68 |
| **Qwen3.5-VL-2B + LiveReasoner** | **65.82 / 52.94** | **77.85 / 38.73** | **83.95 / 66.58** | **74.21 / 59.61** |
| Qwen2.5-VL-3B | 56.75 / 31.29 | 36.87 / 21.86 | 44.13 / 29.34 | 67.55 / 45.17 |
| **Qwen2.5-VL-3B + LiveReasoner** | **57.35 / 45.26** | **72.87 / 33.89** | **67.29 / 58.71** | **71.28 / 56.34** |
| Qwen3-VL-2B | 57.15 / 32.74 | 39.20 / 24.61 | 45.81 / 32.17 | 68.45 / 46.29 |
| **Qwen3-VL-2B + LiveReasoner** | **60.32 / 48.13** | **74.53 / 36.58** | **80.24 / 63.86** | **72.32 / 57.93** |
| LLaVA-1.5-7B | 66.59 / 39.87 | 26.18 / 14.26 | 37.17 / 22.49 | 58.24 / 35.18 |
| **LLaVA-1.5-7B + LiveReasoner** | **68.01 / 46.72** | **60.38 / 28.74** | **70.28 / 52.36** | **69.45 / 50.83** |
| InternVL3-2B | 60.59 / 35.19 | 36.18 / 21.47 | 45.45 / 33.25 | 71.86 / 52.16 |
| **InternVL3-2B + LiveReasoner** | **63.84 / 43.27** | **72.38 / 47.81** | **69.03 / 60.42** | **76.53 / 58.57** |

For Qwen3.5-VL-2B, LiveReasoner improves Acc by **37.14 percentage points on FLBE-Chicken** and **35.56 percentage points on FLBE-Sheep**. The manuscript also reports precision and recall, graph/perturbation ablations, training-strategy comparisons, random-seed analysis and variability across sampled test subsets.

### Qualitative examples

The paper's pig case study shows more specific evidence for fighting, including mouth-to-neck/shoulder contact and tense, forward-leaning postures, together with exclusion of alternative behaviors. The cow case study grounds feeding in mouth–forage contact rather than relying only on feeding-stall context.

![Pig reasoning comparison](figs/pig_case_study.png)

![Cow reasoning comparison](figs/cow_case_study.png)

*These images are concise textual schematics of the qualitative findings, rather than the original photographic case-study figures.*

## Experimental Settings

The manuscript uses LoRA-based adaptation with **rank 128**, applied to attention and feed-forward layers.

| Setting | SFT | DPO |
|:--|:--|:--|
| Learning rate | 5 × 10⁻⁶ | 5 × 10⁻⁷ |
| Batch size | 8 | 16 |
| Epochs | 1 | 0.6 |
| Preference pairs | — | 139,365 |
| Learning-rate scheduler | — | Cosine decay |

Training and inference for the lightweight MLLMs use **one NVIDIA RTX 4090**; Qwen2.5-VL-32B inference uses **four NVIDIA RTX 4090 GPUs**, as reported in the paper.

### Inference memory reported in the paper

| Backbone | GPUs | Baseline peak memory (GiB) | LiveReasoner peak memory (GiB) |
|:--|--:|--:|--:|
| Qwen3.5-VL-2B | 1 | 4.159 | 4.166 |
| Qwen2.5-VL-3B | 1 | 7.014 | 7.023 |
| Qwen3-VL-2B | 1 | 3.993 | 4.002 |
| LLaVA-1.5-7B | 1 | 14.277 | 14.293 |
| InternVL3-2B | 1 | 5.503 | 5.524 |

The additional peak allocated memory is **0.007–0.021 GiB** across the five lightweight backbones.

## Paper and Citation

**LiveReasoner: Enhancing Interpretable Livestock Behavior Analysis via Graph-Guided Preference Alignment**

The manuscript is under review. A public paper link and BibTeX entry will be added when available.

## Acknowledgements

We thank the creators of the original livestock behavior datasets used to construct FLBE and the annotators who contributed to explanation evaluation.

# LiveReasoner inference code

This inference-only release is extracted from a mixed research workspace. LiveReasoner uses graph-guided preference data for SFT followed by DPO. Its deployed VLM does not require a cross-modal retrieval head or a behavior-spectrum database. Training, graph construction, datasets, images and checkpoints are outside this release.

## File map

- `run_livereasoner.py`: new portable single-image launcher adapted from the confirmed LlamaFactory loading path. Requires an explicit prompt.
- `configs/inference/{qwen25,qwen3,qwen35}.json`: public examples preserving the confirmed templates and ordered SFT/DPO adapter chain.
- `new_inference/`: original shared single-image, batch and multi-GPU utilities. Private path defaults/examples were replaced; model-specific prompts and generation logic are retained.
- `scripts/run_llava_dpo_inference.sh`: parameterized replacement for the private checkpoint sweep. Requires a complete merged SFT model plus its DPO adapter.
- `third_party/llava/`: model architecture, multimodal encoder/projector, loading and image/conversation utilities used by the shared LLaVA scripts.
- `third_party/internvl3/`: local InternVL runtime expected by the shared scripts; no retrieval module.
- `docs/source_manifest.json`: relative sources, hashes where available and adaptation notes.

The batch tools are shared infrastructure, not evidence that every backbone has an approved final LiveReasoner checkpoint. Three Qwen adapter chains are confirmed. Final InternVL/LLaVA DPO deployment selections remain to be confirmed; no arbitrary checkpoint is designated as final.

## Dependencies

Use separate Python environments for legacy LLaVA, InternVL and recent Qwen/LlamaFactory. Do not combine their dependency snapshots.

The portable launcher imports `llamafactory.chat.ChatModel`. Install LlamaFactory and multimodal dependencies supporting your backbone. The inspected local LlamaFactory commit was `0338b6d20f9ecf4313030a4c3d38c8a1ea6b8604`; public upstream availability of this exact commit has not been verified. No LlamaFactory source is vendored. `docs/environment_snapshots.json` records installed metadata, not a tested clean-install recipe.

For LLaVA, add its retained runtime:

```bash
export PYTHONPATH="$PWD/third_party/llava:${PYTHONPATH:-}"
```

For InternVL, add its retained runtime in its own environment:

```bash
export PYTHONPATH="$PWD/third_party/internvl3:${PYTHONPATH:-}"
```

`models/`, `checkpoints/` and `outputs/` are ignored by Git. Obtain backbone models from their providers under their terms. LiveReasoner checkpoints are not distributed in this release.

## Qwen adapter-chain inference

Place existing backbones/adapters at the example paths or edit a config under `configs/inference/`. Relative model and adapter paths resolve three parent levels above the config file (the repository root). Absolute paths are accepted. Custom configs must retain that layout to use relative paths.

The order is `[SFT, DPO]`; LlamaFactory merges adapters sequentially for inference. Do not apply a DPO adapter to the original unadapted backbone when training used an SFT reference.

```bash
python run_livereasoner.py \
  --config configs/inference/qwen25.json --image /path/to/image.jpg \
  --prompt 'Identify the visible livestock behaviors and explain the visual evidence.' \
  --dry-run

CUDA_VISIBLE_DEVICES=0 python run_livereasoner.py \
  --config configs/inference/qwen25.json --image /path/to/image.jpg \
  --prompt 'Identify the visible livestock behaviors and explain the visual evidence.' \
  --output outputs/prediction.json
```

The prompt is a usage demonstration, not the paper evaluation prompt. The portable launcher uses an explicit image pixel budget (default 50176), a 512-token limit and user-controlled decoding. It does not reproduce the paper tables or original fixed-size memory probe. Reproduction requires matching species-specific prompts, taxonomy, preprocessing and evaluation protocols. Outputs include user image paths; review before sharing.

## Shared batch tools

Input JSON is a list of records with an `image` field, for example:

```json
[{"id": "example-1", "image": "/path/to/image.jpg"}]
```

Qwen2.5 baseline or complete merged model:

```bash
python new_inference/run_qwen_batch_inference.py \
  --input_json /path/to/samples.json --animal cow \
  --model_path /path/to/complete-qwen-model --output_dir outputs/qwen
```

This direct Qwen script does not load ordered adapters. Use the portable launcher for the supplied configs or export a complete model with the correct adapter chain. This script is not advertised as a universal Qwen3.5 loader.

LLaVA:

```bash
export PYTHONPATH="$PWD/third_party/llava:${PYTHONPATH:-}"
python new_inference/run_llava_batch_inference.py \
  --input_json /path/to/samples.json --animal cow \
  --model_path /path/to/dpo-adapter \
  --model_base /path/to/complete-merged-sft-model \
  --lora_adapter_only --output_dir outputs/llava
```

InternVL baseline or compatible complete model:

```bash
export PYTHONPATH="$PWD/third_party/internvl3:${PYTHONPATH:-}"
python new_inference/run_internvl_batch_inference.py \
  --input_json /path/to/samples.json --animal cow \
  --model_path /path/to/InternVL3-2B --output_dir outputs/internvl
```

Use the corresponding `_parallel.py` entry point for multi-GPU launches; inspect `--help` for options. InternVL batch size groups processing/progress; image inference remains sequential within each batch.

## Exclusions and validation

Remote API scripts containing credential-like literals are excluded, as are retrieval heads, behavior-spectrum loaders, two-stage retrieval scripts, logs, private manifests, SSH settings, credentials, images and weights. Server originals are unchanged.

See `docs/VALIDATION.json`. Compilation, CLI import/help and checkpoint-path validation do not establish numerical equivalence or reproduce paper metrics. The new portable launcher has not undergone full GPU generation testing during release preparation.

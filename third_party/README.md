# Third-party runtimes

- `llava/`: runtime extracted from the project LLaVA checkout at commit `c121f0432da27facab705978f83c4ada465e46fd`. The working tree may contain local changes; extracted-source hashes are recorded in `docs/source_manifest.json`. Upstream: https://github.com/haotian-liu/LLaVA . Original license retained at `llava/LICENSE`. Deployment path examples were replaced where present.
- `internvl3/`: local runtime used with InternVL3-2B. Upstream: https://github.com/OpenGVLab/InternVL . Source headers identify the MIT license; its license from the project's InternVL checkout is retained at `internvl3/LICENSE`. No model weights or retrieval head are included.

Weights, vision-tower weights and other dependencies have their own terms. LlamaFactory, Transformers, PyTorch and PEFT remain external dependencies. No blanket license is assigned to the authors' code here; the repository owner can select it separately.

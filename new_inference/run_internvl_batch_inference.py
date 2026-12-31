"""InternVL baseline 批量推理脚本（单进程）。

与 LLaVA/Qwen 结构一致，位于 new_inference 下：
  - run_internvl_single_inference.py  单样本
  - run_internvl_batch_inference.py  本脚本，单进程批量
  - run_internvl_batch_inference_parallel.py  多 GPU 并行（内部调用本脚本）

读取包含图片路径的 JSON，使用 InternVL 模型（如 InternVL3-2B）对每张图片进行行为分析；动物与行为列表由 --animal 确定。
输出 JSONL（index, id, image, prompt, generated_text）。

用法：
  python ./new_inference/run_internvl_batch_inference.py \\
    --input_json ./data/label/chicken_part/test/chicken_test_samples_all.json \\
    --model_path ./models/OpenGVLab__InternVL3-2B \\
    --output_dir ./data/eval_data/new_inference/baseline/internvl_baseline_infer_chicken_all \\
    --animal chicken \\
    --device cuda:0 \\
    --batch_size 4 \\
    --max_new_tokens 512 \\
    --temperature 0.2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from transformers import AutoTokenizer


ANIMAL_BEHAVIORS = {
    "chicken": ["Feeding", "Sitting", "Wing-flapping", "walking"],
    "cow": [
        "Drinking", "Feeding", "Grooming (social or self)", "Lying",
        "Lying-self-grooming", "Ruminating", "Standing", "Standing-self-grooming",
        "Walking", "standing",
    ],
    "pig": [
        "Aggression", "Comfort Behavior", "Exploration", "Lying", "Sitting",
        "Standing", "drinking", "feeding", "playing",
    ],
    "sheep": [
        "Exploratory behavior", "Feeding", "Self-maintenance",
        "Standing idle", "Walking",
    ],
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INPUT_SIZE = 448


def read_items(input_json: str) -> List[Dict[str, Any]]:
    """读取输入 JSON，返回样本列表。"""
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("data", "items", "samples", "records"):
            if k in data and isinstance(data[k], list):
                return data[k]
        out = [v for v in data.values() if isinstance(v, dict)]
        if out:
            return out
    raise ValueError(f"不支持的 JSON 格式: {input_json}")


def ensure_dir(p: str) -> str:
    """确保目录存在。"""
    Path(p).mkdir(parents=True, exist_ok=True)
    return p


def load_image(image_path: str) -> Image.Image:
    """加载图片为 RGB。"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")
    return Image.open(image_path).convert("RGB")


def build_transform(input_size: int = DEFAULT_INPUT_SIZE) -> T.Compose:
    """InternVL 图像预处理。"""
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def image_to_pixel_values(
    image: Image.Image,
    input_size: int = DEFAULT_INPUT_SIZE,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """PIL -> [1, 3, H, W]。"""
    transform = build_transform(input_size)
    return transform(image).unsqueeze(0).to(dtype)


def build_prompt(animal: str, behaviors: List[str]) -> str:
    """行为分类提示词（与 LLaVA/Qwen 一致）。"""
    behaviors_list = "\n".join([f"- {b}" for b in behaviors])
    return (
        f"You are an expert in animal behavior classification.\n\n"
        f"The animal species in the image is: {animal.capitalize()}.\n\n"
        f"Task:\n"
        f"1) Classify the behavior in the image by selecting ONLY from the following behavior list:\n\n"
        f"{behaviors_list}\n\n"
        f"2) Select 0-2 behaviors that best match what you observe in the image.\n"
        f"   IMPORTANT: You can select 1 or 2 behaviors. Only select behaviors that have clear and obvious visual evidence.\n"
        f"   If no behavior from the list is clearly observable, return an empty actions array.\n"
        f"   DO NOT select behaviors just to reach 2 behaviors. Be conservative and only select when you are confident.\n"
        f"3) You MUST use the EXACT behavior names from the list above. Do NOT create new behavior names or use variations.\n"
        f"4) For each selected behavior, provide an interpretable explanation grounded strictly in visible evidence.\n"
        f"   Only select behaviors that are clearly observable in the image. Do not guess beyond what is visible.\n\n"
        f"Return ONLY valid JSON in the following format:\n"
        f'{{\n  "species": "{animal}",\n  "actions": [\n    {{ "action": "...", "interpretable_explanation": "..." }}\n  ]\n}}'
    )


def load_model_and_tokenizer(model_path: str, device: str):
    """加载 InternVL 模型与 tokenizer。"""
    model_path = os.path.abspath(model_path)
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    from internvl3_local.modeling_internvl_chat import InternVLChatModel

    dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = InternVLChatModel.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="auto" if device.startswith("cuda") else None,
    ).eval()
    return model, tokenizer


@torch.inference_mode()
def generate_behavior_batch(
    model,
    tokenizer,
    image_paths: List[str],
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    do_sample: bool = True,
    repetition_penalty: float = 1.05,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> List[str]:
    """
    对多张图片依次调用 chat，返回生成的文本列表（与 image_paths 一一对应）。
    """
    if not image_paths:
        return []
    results = []
    dtype = next(model.parameters()).dtype
    for image_path in image_paths:
        try:
            image = load_image(image_path)
            pixel_values = image_to_pixel_values(image, input_size=input_size, dtype=dtype).to(model.device)
            question = "<image>\n" + prompt_text
            gen_cfg = dict(
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                repetition_penalty=repetition_penalty,
            )
            out = model.chat(tokenizer, pixel_values, question, gen_cfg)
            results.append((out or "").strip())
        except Exception as e:
            print(f"  警告: 处理 {image_path} 失败: {e}")
            results.append("")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="InternVL 批量 baseline 推理（行为分析）")
    parser.add_argument("--input_json", type=str, required=True, help="输入 JSON（含图片路径）")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/OpenGVLab__InternVL3-2B",
        help="InternVL 模型目录",
    )
    parser.add_argument("--output_dir", type=str, default="./data/eval_data", help="输出目录")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="设备")
    parser.add_argument("--image_key", type=str, default="image", help="JSON 中图片路径键名")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.2, help="温度")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="重复惩罚")
    parser.add_argument("--no_sample", action="store_true", help="贪婪解码")
    parser.add_argument("--batch_size", type=int, default=4, help="每批样本数（逐张推理，仅影响进度划分）")
    parser.add_argument("--limit", type=int, default=0, help="限制样本数（0 不限制）")
    parser.add_argument("--animal", type=str, required=True, choices=["chicken", "cow", "pig", "sheep"], help="动物物种")
    parser.add_argument("--progress_prefix", type=str, default="", help="进度条前缀")
    parser.add_argument("--input_size", type=int, default=DEFAULT_INPUT_SIZE, help="图像预处理边长")

    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    output_jsonl = os.path.join(output_dir, "internvl_results.jsonl")

    print(f"正在读取输入: {args.input_json}")
    items = read_items(args.input_json)
    if args.limit and args.limit > 0:
        items = items[: args.limit]
        print(f"限制处理数量: {args.limit}")
    print(f"共 {len(items)} 个样本")

    print(f"正在加载模型: {args.model_path}")
    model, tokenizer = load_model_and_tokenizer(args.model_path, args.device)
    print("模型加载完成")

    animal_lower = args.animal.lower()
    if animal_lower not in ANIMAL_BEHAVIORS:
        raise ValueError(f"不支持的动物: {args.animal}，支持: {list(ANIMAL_BEHAVIORS.keys())}")
    behaviors = ANIMAL_BEHAVIORS[animal_lower]
    prompt = build_prompt(args.animal, behaviors)

    progress_prefix = args.progress_prefix.strip()
    total_batches = (len(items) + args.batch_size - 1) // args.batch_size

    with open(output_jsonl, "w", encoding="utf-8") as wf:
        with tqdm(total=len(items), desc=progress_prefix or "处理样本", unit="样本") as pbar:
            for batch_start in range(0, len(items), args.batch_size):
                batch_end = min(batch_start + args.batch_size, len(items))
                batch_items = items[batch_start:batch_end]
                batch_num = batch_start // args.batch_size + 1
                desc_text = f"{progress_prefix} 批次 {batch_num}/{total_batches}" if progress_prefix else f"批次 {batch_num}/{total_batches}"
                pbar.set_description(desc_text)

                batch_image_paths = []
                batch_metadata = []
                for idx, item in enumerate(batch_items):
                    global_idx = batch_start + idx
                    image_path = item.get(args.image_key) or item.get("image_path") or item.get("img")
                    if not image_path:
                        wf.write(json.dumps({"index": global_idx, "error": "missing image path", "item": item}, ensure_ascii=False) + "\n")
                        continue
                    image_path = str(image_path)
                    if not os.path.exists(image_path):
                        wf.write(json.dumps({"index": global_idx, "image": image_path, "error": "image not found"}, ensure_ascii=False) + "\n")
                        continue
                    batch_image_paths.append(image_path)
                    batch_metadata.append({
                        "index": global_idx,
                        "item": item,
                        "image_path": image_path,
                    })

                if not batch_image_paths:
                    pbar.update(len(batch_items))
                    continue

                try:
                    generated_texts = generate_behavior_batch(
                        model=model,
                        tokenizer=tokenizer,
                        image_paths=batch_image_paths,
                        prompt_text=prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        do_sample=not args.no_sample,
                        repetition_penalty=args.repetition_penalty,
                        input_size=args.input_size,
                    )
                    for metadata, generated_text in zip(batch_metadata, generated_texts):
                        rec = {
                            "index": metadata["index"],
                            "id": metadata["item"].get("id", f"sample_{metadata['index']}"),
                            "image": metadata["image_path"],
                            "prompt": prompt,
                            "generated_text": generated_text,
                        }
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    wf.flush()
                except Exception as e:
                    print(f"\n错误: 批次处理失败: {e}")
                    import traceback
                    traceback.print_exc()
                    for metadata in batch_metadata:
                        wf.write(json.dumps({"index": metadata["index"], "image": metadata["image_path"], "error": str(e)}, ensure_ascii=False) + "\n")
                pbar.update(len(batch_items))

    print(f"\n处理完成，结果已保存到: {output_jsonl}")


if __name__ == "__main__":
    main()

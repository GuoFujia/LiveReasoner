#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InternVL baseline 单样本推理脚本。

对单张图片进行行为分析推理，使用本地 InternVL 模型（如 InternVL3-2B，无检索、无微调）。
输出格式与 LLaVA/Qwen 一致（index, id, image, prompt, generated_text）。

运行前需将模型目录加入 PYTHONPATH，以便导入 internvl3_local（若模型为 InternVL3-2B）。

用法：
  python ./new_inference/run_internvl_single_inference.py \\
    --image_path /path/to/image.jpg \\
    --model_path ./models/OpenGVLab__InternVL3-2B \\
    --output_dir ./data/eval_data/new_inference/baseline/internvl_single \\
    --animal chicken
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
from transformers import AutoTokenizer


# 动物物种与行为列表映射（与 LLaVA/Qwen baseline 一致）
ANIMAL_BEHAVIORS = {
    "chicken": [
        "Feeding",
        "Sitting",
        "Wing-flapping",
        "walking",
    ],
    "cow": [
        "Drinking",
        "Feeding",
        "Grooming (social or self)",
        "Lying",
        "Lying-self-grooming",
        "Ruminating",
        "Standing",
        "Standing-self-grooming",
        "Walking",
        "standing",
    ],
    "pig": [
        "Aggression",
        "Comfort Behavior",
        "Exploration",
        "Lying",
        "Sitting",
        "Standing",
        "drinking",
        "feeding",
        "playing",
    ],
    "sheep": [
        "Exploratory behavior",
        "Feeding",
        "Self-maintenance",
        "Standing idle",
        "Walking",
    ],
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INPUT_SIZE = 448


def load_image(image_path: str) -> Image.Image:
    """
    加载图片为 RGB PIL Image。

    参数:
        image_path: 图片路径

    返回:
        PIL Image 对象
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")
    return Image.open(image_path).convert("RGB")


def build_transform(input_size: int = DEFAULT_INPUT_SIZE) -> T.Compose:
    """
    构建 InternVL 图像预处理（Resize + Normalize）。

    参数:
        input_size: 目标边长（如 448）

    返回:
        torchvision Compose 变换
    """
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
    """
    将 PIL 图转为 InternVL 所需的 pixel_values [1, 3, H, W]。

    参数:
        image: PIL Image
        input_size: 边长
        dtype: 输出张量类型

    返回:
        shape [1, 3, input_size, input_size]
    """
    transform = build_transform(input_size)
    pixel = transform(image).unsqueeze(0)
    return pixel.to(dtype)


def build_prompt(animal: str, behaviors: List[str]) -> str:
    """
    构建行为分类提示词（与 LLaVA/Qwen baseline 一致）。

    参数:
        animal: 动物物种
        behaviors: 行为列表

    返回:
        提示词字符串
    """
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


def load_model_and_tokenizer(
    model_path: str,
    device: str,
    input_size: int = DEFAULT_INPUT_SIZE,
):
    """
    加载 InternVL 模型与 tokenizer。会将 model_path 加入 sys.path 以导入 internvl3_local。

    参数:
        model_path: 模型目录（如 OpenGVLab__InternVL3-2B）
        device: 设备字符串，如 cuda:0
        input_size: 图像输入边长（保留参数，当前实现固定 448）

    返回:
        (model, tokenizer) 元组
    """
    model_path = os.path.abspath(model_path)
    if model_path not in sys.path:
        sys.path.insert(0, model_path)

    from internvl3_local.modeling_internvl_chat import InternVLChatModel

    dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = InternVLChatModel.from_pretrained(
        model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="auto" if device.startswith("cuda") else None,
    ).eval()

    return model, tokenizer


@torch.inference_mode()
def run_single_inference(
    model,
    tokenizer,
    image_path: str,
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    do_sample: bool = True,
    repetition_penalty: float = 1.05,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> str:
    """
    对单张图片执行一次行为分析推理。

    参数:
        model: InternVL 模型
        tokenizer: 分词器
        image_path: 图片路径
        prompt_text: 文本提示
        max_new_tokens: 最大生成 token 数
        temperature: 采样温度（do_sample=True 时有效）
        do_sample: 是否采样
        repetition_penalty: 重复惩罚
        input_size: 图像预处理边长

    返回:
        生成的文本
    """
    image = load_image(image_path)
    dtype = next(model.parameters()).dtype
    pixel_values = image_to_pixel_values(image, input_size=input_size, dtype=dtype)
    pixel_values = pixel_values.to(model.device)

    question = "<image>\n" + prompt_text
    gen_cfg = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        repetition_penalty=repetition_penalty,
    )
    out = model.chat(tokenizer, pixel_values, question, gen_cfg)
    return (out or "").strip()


def ensure_dir(p: str) -> str:
    """确保目录存在并返回路径。"""
    Path(p).mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    """单样本推理主流程。"""
    parser = argparse.ArgumentParser(description="InternVL 单样本 baseline 推理（行为分析）")
    parser.add_argument("--image_path", type=str, required=True, help="输入图片路径")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/OpenGVLab__InternVL3-2B",
        help="InternVL 模型目录（如 InternVL3-2B）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/eval_data/new_inference/baseline/internvl_single",
        help="输出目录",
    )
    parser.add_argument("--output_file", type=str, default=None, help="输出 JSONL 路径（不指定则用 output_dir/internvl_single_results.jsonl）")
    parser.add_argument("--animal", type=str, required=True, choices=["chicken", "cow", "pig", "sheep"], help="动物物种")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="设备")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.2, help="采样温度")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="重复惩罚")
    parser.add_argument("--no_sample", action="store_true", help="使用贪婪解码")
    parser.add_argument("--sample_id", type=str, default=None, help="样本 ID（默认用图片文件名）")
    parser.add_argument("--input_size", type=int, default=DEFAULT_INPUT_SIZE, help="图像预处理边长")

    args = parser.parse_args()

    animal_lower = args.animal.lower()
    if animal_lower not in ANIMAL_BEHAVIORS:
        raise ValueError(f"不支持的动物: {args.animal}，支持: {list(ANIMAL_BEHAVIORS.keys())}")
    behaviors = ANIMAL_BEHAVIORS[animal_lower]
    prompt_text = build_prompt(args.animal, behaviors)

    image_path = os.path.abspath(args.image_path)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    if args.output_file:
        output_jsonl = args.output_file
        out_dir = os.path.dirname(output_jsonl)
        if out_dir:
            ensure_dir(out_dir)
    else:
        ensure_dir(args.output_dir)
        output_jsonl = os.path.join(args.output_dir, "internvl_single_results.jsonl")

    print(f"正在加载模型: {args.model_path}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_path,
        args.device,
        input_size=args.input_size,
    )
    print("模型加载完成，开始推理...")

    try:
        generated_text = run_single_inference(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            prompt_text=prompt_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=not args.no_sample,
            repetition_penalty=args.repetition_penalty,
            input_size=args.input_size,
        )
    except Exception as e:
        rec = {
            "index": 0,
            "id": args.sample_id or os.path.basename(image_path),
            "image": image_path,
            "prompt": prompt_text,
            "error": str(e),
        }
        with open(output_jsonl, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        raise SystemExit(f"单样本推理失败: {e}") from e

    sample_id = args.sample_id or os.path.splitext(os.path.basename(image_path))[0]
    rec: Dict[str, Any] = {
        "index": 0,
        "id": sample_id,
        "image": image_path,
        "prompt": prompt_text,
        "generated_text": generated_text,
    }
    with open(output_jsonl, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"推理完成，结果已保存到: {output_jsonl}")


if __name__ == "__main__":
    main()

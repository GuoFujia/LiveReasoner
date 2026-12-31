#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLaVA 单样本 baseline 推理脚本。

对单张图片进行行为分析推理，使用本地 LLaVA 模型（无检索、无微调）。
输出格式与批量推理一致（index, id, image, prompt, generated_text），便于与 batch/并行结果合并评估。

使用前请确保 LLaVA 包在 PYTHONPATH 中（例如在 LLaVA-SFT 目录下执行，或设置 PYTHONPATH）。

用法：
  python ./new_inference/run_llava_single_inference.py \\
    --image_path /path/to/image.jpg \\
    --model_path ./models/liuhaotian__llava-v1.5-7b \\
    --output_dir ./data/eval_data/new_inference/baseline/llava_single \\
    --animal chicken
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image

# LLaVA 相关导入（需在 LLaVA 环境中或 PYTHONPATH 包含 LLaVA）
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
)


# 动物物种与行为列表映射（与 batch 脚本一致）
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


def load_image(image_path: str) -> Image.Image:
    """
    加载图片。

    参数:
        image_path: 图片路径

    返回:
        PIL Image 对象
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    image = Image.open(image_path).convert("RGB")
    return image


def build_prompt(animal: str, behaviors: List[str]) -> str:
    """
    构建行为分类提示词。

    参数:
        animal: 动物物种名称（chicken, cow, pig, sheep）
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


def build_conversation(text_prompt: str, model_config) -> Tuple[str, Any]:
    """
    构建 LLaVA 对话模板。

    参数:
        text_prompt: 文本提示
        model_config: 模型配置

    返回:
        (完整 prompt 文本, 对话对象)
    """
    conversation = conv_templates["llava_v1"].copy()

    if model_config.mm_use_im_start_end:
        content = (
            DEFAULT_IM_START_TOKEN
            + DEFAULT_IMAGE_TOKEN
            + DEFAULT_IM_END_TOKEN
            + "\n"
            + text_prompt
        )
    else:
        content = DEFAULT_IMAGE_TOKEN + "\n" + text_prompt

    conversation.append_message(conversation.roles[0], content)
    conversation.append_message(conversation.roles[1], None)
    final_prompt = conversation.get_prompt()
    return final_prompt, conversation


def post_process_output(
    raw_text: str,
    text_prompt: str,
    conversation,
) -> str:
    """
    后处理生成结果，去除 prompt 与分隔符。

    参数:
        raw_text: 原始生成文本
        text_prompt: 原始文本提示
        conversation: 对话对象

    返回:
        清理后的文本
    """
    stripped = raw_text.strip()
    if stripped.startswith(text_prompt):
        stripped = stripped[len(text_prompt) :].lstrip()
    sep = (
        conversation.sep2
        if conversation.sep_style == SeparatorStyle.TWO
        else conversation.sep
    )
    if stripped.endswith(sep):
        stripped = stripped[: -len(sep)].strip()
    return stripped


@torch.inference_mode()
def run_single_inference(
    model,
    tokenizer,
    image_processor,
    image_path: str,
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    """
    对单张图片执行一次行为分析推理。

    参数:
        model: LLaVA 模型
        tokenizer: 分词器
        image_processor: 图像处理器
        image_path: 图片路径
        prompt_text: 文本提示
        max_new_tokens: 最大生成 token 数
        temperature: 温度
        top_p: top_p

    返回:
        生成的文本（已后处理）
    """
    device = next(model.parameters()).device
    image = load_image(image_path)
    full_prompt, conversation = build_conversation(prompt_text, model.config)

    image_tensor = process_images(
        [image],
        image_processor,
        model.config,
    ).to(
        device,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
    input_ids = tokenizer_image_token(
        full_prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(device)

    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        image_sizes=[image.size],
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    return post_process_output(full_text, prompt_text, conversation)


def ensure_dir(p: str) -> str:
    """确保目录存在并返回路径。"""
    Path(p).mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    """单样本推理主流程：解析参数、加载模型、推理并写入结果。"""
    parser = argparse.ArgumentParser(
        description="LLaVA 单样本 baseline 推理（行为分析）",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="输入图片路径",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/liuhaotian__llava-v1.5-7b",
        help="LLaVA 模型路径",
    )
    parser.add_argument(
        "--model_base",
        type=str,
        default=None,
        help="模型基础路径（用于 LoRA 等）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/eval_data/new_inference/baseline/llava_single",
        help="输出目录（用于生成 output 文件名）",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="输出 JSONL 文件路径（不指定则用 output_dir/llava_single_results.jsonl）",
    )
    parser.add_argument(
        "--animal",
        type=str,
        required=True,
        choices=["chicken", "cow", "pig", "sheep"],
        help="动物物种",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="设备",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="最大生成 token 数",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="采样温度",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="top_p",
    )
    parser.add_argument(
        "--sample_id",
        type=str,
        default=None,
        help="样本 ID（不指定则用 image 文件名）",
    )

    args = parser.parse_args()

    animal_lower = args.animal.lower()
    if animal_lower not in ANIMAL_BEHAVIORS:
        raise ValueError(
            f"不支持的动物: {args.animal}，支持: {list(ANIMAL_BEHAVIORS.keys())}"
        )
    behaviors = ANIMAL_BEHAVIORS[animal_lower]
    prompt_text = build_prompt(args.animal, behaviors)

    image_path = os.path.abspath(args.image_path)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    # 输出路径
    if args.output_file:
        output_jsonl = args.output_file
        out_dir = os.path.dirname(output_jsonl)
        if out_dir:
            ensure_dir(out_dir)
    else:
        ensure_dir(args.output_dir)
        output_jsonl = os.path.join(args.output_dir, "llava_single_results.jsonl")

    # 加载模型
    print(f"正在加载模型: {args.model_path}")
    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path,
        args.model_base,
        model_name,
        device_map="auto" if args.device.startswith("cuda") else None,
    )
    model.eval()
    print("模型加载完成，开始推理...")

    try:
        generated_text = run_single_inference(
            model=model,
            tokenizer=tokenizer,
            image_processor=image_processor,
            image_path=image_path,
            prompt_text=prompt_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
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

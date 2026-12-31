"""批量调用本地 Qwen2.5-VL 模型进行行为分析推理。

该脚本读取包含图片路径的 JSON 文件，使用 Qwen2.5-VL 模型对每张图片进行行为分析。
模型从给定的行为列表中选择匹配的行为，动物物种和行为列表根据 --animal 参数自动确定。

支持真正的批处理，一次处理多张图片以提高效率。

输入格式：
- JSON 文件，包含 image 字段（图片路径）

输出格式：
- JSONL 文件，每行包含模型对每个样本的完整输出

使用方法：
python run_qwen_batch_inference.py \
    --input_json ./data/label/chicken_part/test/chicken_test_samples_all.json \
    --model_path ./models/Qwen__Qwen2.5-VL-3B-Instruct \
    --output_dir ./data/eval_data \
    --animal chicken \
    --device cuda:0 \
    --batch_size 4 \
    --max_new_tokens 512 \
    --temperature 0.2
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from tqdm import tqdm


# 动物物种和行为列表的映射
ANIMAL_BEHAVIORS = {
    "chicken": [
        "Feeding",
        "Sitting",
        "Wing-flapping",
        "walking"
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
        "standing"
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
        "playing"
    ],
    "sheep": [
        "Exploratory behavior",
        "Feeding",
        "Self-maintenance",
        "Standing idle",
        "Walking"
    ]
}


def read_items(input_json: str) -> List[Dict[str, Any]]:
    """
    读取输入 JSON 文件。
    
    参数:
        input_json: JSON 文件路径
    
    返回:
        数据项列表
    """
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if isinstance(data, list):
        return data
    
    if isinstance(data, dict):
        # 支持 {"data": [...]} 或 {"items": [...]} 等格式
        for k in ("data", "items", "samples", "records"):
            if k in data and isinstance(data[k], list):
                return data[k]
        
        # 支持字典键为图片 ID 的格式
        out = []
        for _, v in data.items():
            if isinstance(v, dict):
                out.append(v)
        if out:
            return out
    
    raise ValueError(f"不支持的 JSON 格式: {input_json}")


def ensure_dir(p: str) -> str:
    """
    确保目录存在。
    
    参数:
        p: 目录路径
    
    返回:
        目录路径
    """
    Path(p).mkdir(parents=True, exist_ok=True)
    return p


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
    # 构建行为列表
    behaviors_list = "\n".join([f"- {behavior}" for behavior in behaviors])
    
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
        f"{{\n"
        f'  "species": "{animal}",\n'
        f'  "actions": [\n'
        f"    {{\n"
        f'      "action": "...",\n'
        f'      "interpretable_explanation": "..."\n'
        f"    }}\n"
        f"  ]\n"
        f"}}"
    )


def build_messages(image_path: str, prompt_text: str) -> List[Dict[str, Any]]:
    """
    构建 Qwen2.5-VL 的消息格式。
    
    参数:
        image_path: 图片路径
        prompt_text: 文本提示
    
    返回:
        消息列表
    """
    # Qwen2.5-VL 支持直接使用本地绝对路径
    image_path_abs = os.path.abspath(image_path)
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path_abs},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    
    return messages


@torch.inference_mode()
def generate_behavior_batch(
    model,
    processor,
    image_paths: List[str],
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> List[str]:
    """
    批量生成行为分析（真正的批处理）。
    
    参数:
        model: Qwen2.5-VL 模型
        processor: 处理器
        image_paths: 图片路径列表
        prompt_text: 文本提示
        max_new_tokens: 最大生成 token 数
        temperature: 温度参数
        top_p: top_p 参数
    
    返回:
        生成的文本列表
    """
    if not image_paths:
        return []
    
    model_device = next(model.parameters()).device
    
    # 构建所有消息
    messages_list = []
    valid_indices = []
    
    for idx, image_path in enumerate(image_paths):
        try:
            # 检查图片是否存在
            if not os.path.exists(image_path):
                continue

            # 预先验证图片可读，避免进入 HF loader 后报 base64/padding 错误
            _ = load_image(image_path)

            messages = build_messages(image_path, prompt_text)
            messages_list.append(messages)
            valid_indices.append(idx)
        except Exception as e:
            print(f"  警告: 无法处理图片 {image_path}: {e}")
            continue
    
    if not messages_list:
        return [""] * len(image_paths)
    
    # 批量处理：设置 padding_side 为 left（批量生成必需）
    processor.tokenizer.padding_side = 'left'
    
    try:
        # 准备输入
        inputs = processor.apply_chat_template(
            messages_list,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,  # 批量生成需要 padding
        )
        
        # 移动到模型设备
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        input_ids_tensor = inputs.get("input_ids")
        if input_ids_tensor is None:
            raise ValueError("processor.apply_chat_template 未返回 input_ids")
        
        # 批量生成
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        
        # Trim 生成的 token（去除输入部分）
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(input_ids_tensor, generated_ids)
        ]
        
        # 批量解码
        output_texts = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        
        # 为无效的图片路径填充空字符串
        final_results = [""] * len(image_paths)
        for valid_idx, result in zip(valid_indices, output_texts):
            final_results[valid_idx] = result.strip()
        
        return final_results
        
    except Exception as e:
        print(f"  警告: 批量生成失败，回退到逐个处理: {e}")
        import traceback
        traceback.print_exc()
        
        # 回退到逐个处理
        results = []
        for image_path in image_paths:
            try:
                result = generate_behavior_single(
                    model=model,
                    processor=processor,
                    image_path=image_path,
                    prompt_text=prompt_text,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                results.append(result)
            except Exception as e2:
                print(f"  错误: 处理 {image_path} 失败: {e2}")
                results.append("")
        
        return results


@torch.inference_mode()
def generate_behavior_single(
    model,
    processor,
    image_path: str,
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    """
    单个样本生成行为分析（回退方案）。
    
    参数:
        model: Qwen2.5-VL 模型
        processor: 处理器
        image_path: 图片路径
        prompt_text: 文本提示
        max_new_tokens: 最大生成 token 数
        temperature: 温度参数
        top_p: top_p 参数
    
    返回:
        生成的文本
    """
    model_device = next(model.parameters()).device
    
    # 构建消息
    # 预先验证图片可读
    _ = load_image(image_path)
    messages = build_messages(image_path, prompt_text)
    
    # 准备输入
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    
    # 移动到模型设备
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    input_ids_tensor = inputs.get("input_ids")
    if input_ids_tensor is None:
        raise ValueError("processor.apply_chat_template 未返回 input_ids")
    
    # 生成
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )
    
    # Trim 生成的 token
    generated_ids_trimmed = generated_ids[0][len(input_ids_tensor[0]):]
    
    # 解码
    output_text = processor.decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    
    return output_text.strip()


def main():
    """主函数。"""
    parser = argparse.ArgumentParser(description="批量调用 Qwen2.5-VL 进行行为分析")
    
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="输入 JSON 文件路径（包含图片路径）"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/Qwen__Qwen2.5-VL-3B-Instruct",
        help="Qwen2.5-VL 模型路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/eval_data",
        help="输出目录"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="设备（cuda:0 或 cpu）"
    )
    parser.add_argument(
        "--image_key",
        type=str,
        default="image",
        help="JSON 中图片路径的键名"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="最大生成 token 数"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="温度参数"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="top_p 参数"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="批处理大小（一次处理多少张图片）"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="限制处理的样本数量（0 表示不限制）"
    )
    parser.add_argument(
        "--flash_attn2",
        action="store_true",
        help="启用 flash_attention_2（如果可用）"
    )
    parser.add_argument(
        "--animal",
        type=str,
        required=True,
        choices=["chicken", "cow", "pig", "sheep"],
        help="动物物种（chicken, cow, pig, sheep）"
    )
    parser.add_argument(
        "--progress_prefix",
        type=str,
        default="",
        help="进度条前缀，用于区分不同进程或GPU"
    )
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = ensure_dir(args.output_dir)
    output_jsonl = os.path.join(output_dir, "qwen_results.jsonl")
    
    # 读取输入数据
    print(f"正在读取输入文件: {args.input_json}")
    items = read_items(args.input_json)
    
    if args.limit and args.limit > 0:
        items = items[:args.limit]
        print(f"限制处理数量为: {args.limit}")
    
    print(f"共 {len(items)} 个样本需要处理")
    
    # 加载模型
    print(f"正在加载模型: {args.model_path}")
    
    if args.device.startswith("cuda"):
        device_map = "auto"
    else:
        device_map = "cpu"
    
    # 加载模型和处理器
    if args.flash_attn2:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            torch_dtype="auto",
            attn_implementation="flash_attention_2",
            device_map=device_map,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            device_map=device_map,
            trust_remote_code=True,
        )
    
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    
    model.eval()
    print("模型加载完成")
    
    # 获取行为列表
    animal_lower = args.animal.lower()
    if animal_lower not in ANIMAL_BEHAVIORS:
        raise ValueError(f"不支持的动物物种: {args.animal}。支持的物种: {list(ANIMAL_BEHAVIORS.keys())}")
    
    behaviors = ANIMAL_BEHAVIORS[animal_lower]
    print(f"使用动物物种: {args.animal}，行为列表包含 {len(behaviors)} 个行为")
    
    # 构建提示词
    prompt = build_prompt(args.animal, behaviors)
    
    # 批量处理
    print(f"开始处理，批大小: {args.batch_size}，结果将保存到: {output_jsonl}")
    
    # 计算总批次数
    total_batches = (len(items) + args.batch_size - 1) // args.batch_size
    
    # 进度条前缀（用于多进程区分）
    progress_prefix = args.progress_prefix.strip()
    base_desc = progress_prefix if progress_prefix else "处理样本"
    
    with open(output_jsonl, "w", encoding="utf-8") as wf:
        # 按批次处理，使用 tqdm 显示进度
        with tqdm(total=len(items), desc=base_desc, unit="样本") as pbar:
            for batch_start in range(0, len(items), args.batch_size):
                batch_end = min(batch_start + args.batch_size, len(items))
                batch_items = items[batch_start:batch_end]
                
                batch_num = batch_start // args.batch_size + 1
                if progress_prefix:
                    desc_text = f"{progress_prefix} 批次 {batch_num}/{total_batches}"
                else:
                    desc_text = f"批次 {batch_num}/{total_batches}"
                pbar.set_description(desc_text)
                
                # 收集本批次的图片路径和元数据
                batch_image_paths = []
                batch_metadata = []
                skipped_count = 0
                
                for idx, item in enumerate(batch_items):
                    global_idx = batch_start + idx
                    
                    # 获取图片路径
                    image_path = item.get(args.image_key) or item.get("image_path") or item.get("img")
                    
                    if not image_path:
                        skipped_count += 1
                        rec = {
                            "index": global_idx,
                            "error": "missing image path",
                            "item": item,
                        }
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        continue
                    
                    image_path = str(image_path)
                    
                    # 检查图片是否存在
                    if not os.path.exists(image_path):
                        skipped_count += 1
                        rec = {
                            "index": global_idx,
                            "image": image_path,
                            "error": "image not found",
                        }
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        continue
                    
                    batch_image_paths.append(image_path)
                    batch_metadata.append({
                        "index": global_idx,
                        "item": item,
                        "image_path": image_path,
                    })
                
                # 如果批次中所有样本都被跳过，更新进度条并继续
                if not batch_image_paths:
                    pbar.update(len(batch_items))
                    continue
                
                try:
                    # 批量生成
                    generated_texts = generate_behavior_batch(
                        model=model,
                        processor=processor,
                        image_paths=batch_image_paths,
                        prompt_text=prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                    
                    # 保存结果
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
                    
                    # 更新进度条（更新已处理的样本数，包括跳过的）
                    pbar.update(len(batch_items))
                    
                except Exception as e:
                    print(f"\n错误: 批次处理失败: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    
                    # 记录错误
                    for metadata in batch_metadata:
                        rec = {
                            "index": metadata["index"],
                            "image": metadata["image_path"],
                            "error": str(e),
                        }
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    
                    # 更新进度条（即使失败也更新，包括跳过的样本）
                    pbar.update(len(batch_items))
                    continue
    
    print(f"\n处理完成！结果已保存到: {output_jsonl}")


if __name__ == "__main__":
    main()


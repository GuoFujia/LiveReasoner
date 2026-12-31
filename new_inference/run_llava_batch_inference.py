"""LLaVA baseline 批量推理脚本（单进程）。

与 Qwen2.5 结构一致，位于 new_inference 下：
  - run_llava_single_inference.py  单样本
  - run_llava_batch_inference.py  本脚本，单进程批量
  - run_llava_batch_inference_parallel.py  多 GPU 并行（内部调用本脚本）

读取包含图片路径的 JSON，使用 LLaVA 模型对每张图片进行行为分析；动物与行为列表由 --animal 确定。
支持批处理，输出 JSONL（index, id, image, prompt, generated_text）。

LoRA 说明：
  - DPO / 仅 adapter 目录（无 non_lora_trainables.bin）：必须 --model_base + --lora_adapter_only
  - SFT 含 non_lora 的目录：可用 --lora_no_merge，或官方 merge 路径（目录名含 lora）
  - merge 乱码/NaN 时可改用 --lora_adapter_only 或 --lora_no_merge

用法：
  python ./new_inference/run_llava_batch_inference.py \
    --input_json ./data/label/chicken_part/test/chicken_test_samples_all.json \
    --model_path ./models/liuhaotian__llava-v1.5-7b \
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
from peft import PeftModel
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoTokenizer

# LLaVA 相关导入
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from llava.utils import disable_torch_init
from llava.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
)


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


def normalize_non_lora_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    将 non_lora_trainables.bin 的键前缀转换为 LlavaLlamaForCausalLM 可 load 的形式。

    参数:
        state_dict: 磁盘读入的原始 state_dict

    返回:
        规整后的权重字典
    """
    try:
        cleaned = {
            (k[11:] if k.startswith("base_model.") else k): v
            for k, v in state_dict.items()
        }
        if any(k.startswith("model.model.") for k in cleaned):
            cleaned = {
                (k[6:] if k.startswith("model.") else k): v
                for k, v in cleaned.items()
            }
        return cleaned
    except Exception as exc:
        raise RuntimeError(f"解析 non_lora 权重键失败: {exc}") from exc


def infer_mm_projector_type_from_non_lora(lora_path: str, fallback: str) -> str:
    """
    根据 non_lora_trainables.bin 的键名推断 mm_projector 结构类型。

    输入:
        lora_path: LoRA/DPO 权重目录
        fallback: config 中已有的 mm_projector_type

    输出:
        如 mlp2x_gelu 或 linear
    """
    blob = os.path.join(lora_path, "non_lora_trainables.bin")
    if not os.path.isfile(blob):
        return fallback or "linear"
    try:
        raw_sd = torch.load(blob, map_location="cpu")
        keys = list(raw_sd.keys())
        has_mlp2x = any("mm_projector.0." in k for k in keys) and any(
            "mm_projector.2." in k for k in keys
        )
        if has_mlp2x:
            return "mlp2x_gelu"
        return fallback or "linear"
    except Exception as exc:
        raise RuntimeError(f"推断 mm_projector_type 失败: {exc}") from exc


def patch_llava_config_for_lora_runtime(
    lora_cfg: LlavaConfig,
    model_base: str,
    lora_path: str,
) -> LlavaConfig:
    """
    补全 LoRA/DPO checkpoint 中缺失的多模态 config（如 mm_vision_tower 为 null）。

    输入:
        lora_cfg: 从 lora_path 读出的 LlavaConfig
        model_base: 完整 LLaVA 基座目录
        lora_path: LoRA/DPO 权重目录

    输出:
        可直接用于 LlavaLlamaForCausalLM.from_pretrained 的配置
    """
    try:
        base_cfg = LlavaConfig.from_pretrained(model_base)
        if not getattr(lora_cfg, "mm_vision_tower", None):
            lora_cfg.mm_vision_tower = base_cfg.mm_vision_tower
        for field_name in (
            "mm_vision_select_layer",
            "mm_vision_select_feature",
            "mm_hidden_size",
            "mm_use_im_patch_token",
            "mm_use_im_start_end",
            "mm_patch_merge_type",
        ):
            if getattr(lora_cfg, field_name, None) is None:
                base_val = getattr(base_cfg, field_name, None)
                if base_val is not None:
                    setattr(lora_cfg, field_name, base_val)
        current_proj = getattr(lora_cfg, "mm_projector_type", None) or "linear"
        lora_cfg.mm_projector_type = infer_mm_projector_type_from_non_lora(
            lora_path, current_proj
        )
        return lora_cfg
    except Exception as exc:
        raise RuntimeError(f"补全 LlavaConfig 失败: {exc}") from exc


def expand_llava_vocab_from_config(model: Any, cfg: LlavaConfig) -> None:
    """
    将词嵌入矩阵扩展到 config.vocab_size，以便加载含 IMAGE token 的 non_lora 权重。

    输入:
        model: 刚 from_pretrained 的 LlavaLlamaForCausalLM
        cfg: 含 vocab_size 的配置

    输出:
        None（原地修改 model）
    """
    try:
        target_vocab = int(getattr(cfg, "vocab_size", 0) or 0)
        current_vocab = model.get_input_embeddings().weight.shape[0]
        if target_vocab > current_vocab:
            model.resize_token_embeddings(target_vocab)
    except Exception as exc:
        raise RuntimeError(f"扩展词表失败: {exc}") from exc


def resize_llava_tokenizer_for_vision(tokenizer: Any, model: Any) -> None:
    """
    根据 config 注册图像占位 token，并扩展词嵌入矩阵。

    参数:
        tokenizer: HuggingFace 分词器
        model: LlavaLlamaForCausalLM（可由 Peft 包装）

    返回:
        None
    """
    try:
        mm_patch = getattr(model.config, "mm_use_im_patch_token", True)
        mm_se = getattr(model.config, "mm_use_im_start_end", False)
        if mm_patch:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_se:
            tokenizer.add_tokens(
                [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN],
                special_tokens=True,
            )
        model.resize_token_embeddings(len(tokenizer))
    except Exception as exc:
        raise RuntimeError(f"多模态词表扩展失败: {exc}") from exc


def attach_llava_image_processor(
    model: Any,
    device_map: Optional[Any],
    device_str: str,
    use_cuda: bool,
) -> Any:
    """
    加载视觉塔权重并返回 image_processor。

    参数:
        model: 多模态语言模型
        device_map: accelerate 设备映射（auto 或单设备 dict）
        device_str: 逻辑设备名，如 cuda:0 / cpu
        use_cuda: 是否使用 GPU

    返回:
        image_processor 对象
    """
    try:
        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model(device_map=device_map)
        if device_map != "auto":
            vt_dtype = torch.float16 if use_cuda else torch.float32
            vision_tower.to(device=device_str, dtype=vt_dtype)
        return vision_tower.image_processor
    except Exception as exc:
        raise RuntimeError(f"初始化视觉塔失败: {exc}") from exc


def build_llava_with_non_lora_weights(
    model_base: str,
    lora_path: str,
    device_map: Any,
) -> Tuple[Any, Any]:
    """
    用 LoRA 目录中的 LlavaConfig + non_lora_trainables 对齐基座权重。

    参数:
        model_base: HuggingFace 格式的完整 LLaVA 路径
        lora_path: 微调输出目录（含 config.json、non_lora_trainables.bin）
        device_map: accelerate 设备映射

    返回:
        (tokenizer, model)
    """
    try:
        cfg = LlavaConfig.from_pretrained(lora_path)
        cfg = patch_llava_config_for_lora_runtime(cfg, model_base, lora_path)
        tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.unk_token
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_base,
            low_cpu_mem_usage=True,
            config=cfg,
            torch_dtype=torch.float16,
            device_map=device_map,
        )
        expand_llava_vocab_from_config(model, cfg)
        blob = os.path.join(lora_path, "non_lora_trainables.bin")
        raw_sd = torch.load(blob, map_location="cpu")
        model.load_state_dict(normalize_non_lora_state_dict(raw_sd), strict=False)
        return tokenizer, model
    except Exception as exc:
        raise RuntimeError(f"构建基座并注入 non_lora 失败: {exc}") from exc


def load_llava_lora_peft_runtime(
    lora_path: str,
    model_base: str,
    device_str: str,
) -> Tuple[Any, Any, Any, int]:
    """
    加载基座、注入 non_lora、挂载 LoRA（不做 merge_and_unload）。

    参数:
        lora_path: LoRA 目录（含 adapter、non_lora_trainables.bin）
        model_base: 完整 LLaVA 基座路径
        device_str: cuda:0 或 cpu

    返回:
        (tokenizer, model, image_processor, context_len)
    """
    try:
        use_cuda = device_str.startswith("cuda")
        device_map = "auto" if use_cuda else {"": device_str}
        tokenizer, model = build_llava_with_non_lora_weights(
            model_base, lora_path, device_map
        )
        model = PeftModel.from_pretrained(model, lora_path)
        model.eval()
        resize_llava_tokenizer_for_vision(tokenizer, model)
        image_processor = attach_llava_image_processor(
            model, device_map, device_str, use_cuda
        )
        ctx = getattr(model.config, "tokenizer_model_max_length", None) or 2048
        return tokenizer, model, image_processor, int(ctx)
    except Exception as exc:
        raise RuntimeError(f"Peft 运行时加载 LoRA 失败: {exc}") from exc


def should_use_lora_adapter_only(model_path: str, model_base: Optional[str]) -> bool:
    """
    判断是否应按「仅 Peft adapter」加载（典型：DPO 输出目录）。

    输入：LoRA/adapter 目录与基座路径。
    输出：True 表示应走 load_llava_lora_adapter_only。
    """
    if not model_base:
        return False
    has_adapter = (
        os.path.isfile(os.path.join(model_path, "adapter_model.safetensors"))
        or os.path.isfile(os.path.join(model_path, "adapter_model.bin"))
        or os.path.isfile(os.path.join(model_path, "adapter_config.json"))
    )
    if not has_adapter:
        return False
    if os.path.isfile(os.path.join(model_path, "non_lora_trainables.bin")):
        return False
    return True


def load_llava_lora_adapter_only(
    lora_path: str,
    model_base: str,
    device_str: str,
) -> Tuple[Any, Any, Any, int]:
    """
    先加载完整 LLaVA 基座，再挂 Peft adapter（不 merge）。

    适用于 DPO 等仅保存 adapter 的目录；避免 adapter 内 config 缺 mm_vision_tower。

    输入：adapter 目录、基座路径、设备字符串。
    输出：(tokenizer, model, image_processor, context_len)。
    """
    try:
        use_cuda = device_str.startswith("cuda")
        model_name = get_model_name_from_path(model_base)
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_base,
            None,
            model_name,
            device_map="auto" if use_cuda else None,
        )
        print("Loading Peft adapter (adapter-only, no merge)...")
        model = PeftModel.from_pretrained(model, lora_path)
        model.eval()
        ctx = getattr(model.config, "tokenizer_model_max_length", None) or int(context_len)
        return tokenizer, model, image_processor, int(ctx)
    except Exception as exc:
        raise RuntimeError(f"adapter-only LoRA 加载失败: {exc}") from exc


def call_llava_generate(
    model: Any,
    input_ids: torch.Tensor,
    *,
    images: torch.Tensor,
    image_sizes: List[Any],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> torch.LongTensor:
    """
    统一封装 generate：PeftModel 需使用 inputs= 关键字。

    参数:
        model: LLaVA 或 Peft 包装模型
        input_ids: 批输入 token id
        images: 视觉张量
        image_sizes: 各图原始尺寸列表
        max_new_tokens: 最大生成长度
        do_sample: 是否采样
        temperature: 温度
        top_p: nucleus 阈值

    返回:
        生成的 token id 张量（含提示部分）
    """
    gen_kw = {
        "images": images,
        "image_sizes": image_sizes,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
    }
    try:
        if isinstance(model, PeftModel):
            return model.generate(inputs=input_ids, **gen_kw)
        return model.generate(input_ids, **gen_kw)
    except Exception as exc:
        raise RuntimeError(f"multimodal generate 失败: {exc}") from exc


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


def rewrite_image_path_if_configured(
    raw_path: str,
    rewrite_from: Optional[str],
    rewrite_to: Optional[str],
) -> str:
    """
    将 JSON 中的图片路径前缀替换为当前机器可用路径。

    参数:
        raw_path: 原始路径字符串
        rewrite_from: 被替换的前缀（与 rewrite_to 成对使用）
        rewrite_to: 替换后的前缀

    返回:
        若不启用替换或前缀不匹配则返回 raw_path，否则返回拼接后的新路径
    """
    try:
        if not rewrite_from or rewrite_to is None:
            return raw_path
        if raw_path.startswith(rewrite_from):
            return rewrite_to + raw_path[len(rewrite_from) :]
    except Exception as exc:
        print(f"警告: 图片路径重写异常 ({raw_path}): {exc}")

    return raw_path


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


def build_conversation(text_prompt: str, model_config) -> Tuple[str, Any]:
    """
    构建对话模板。
    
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
    后处理生成结果，去除 prompt 和分隔符。
    
    参数:
        raw_text: 原始生成的文本
        text_prompt: 原始文本提示
        conversation: 对话对象
    
    返回:
        清理后的文本
    """
    stripped_text = raw_text.strip()
    
    if stripped_text.startswith(text_prompt):
        stripped_text = stripped_text[len(text_prompt):].lstrip()
    
    separator = (
        conversation.sep2
        if conversation.sep_style == SeparatorStyle.TWO
        else conversation.sep
    )
    
    if stripped_text.endswith(separator):
        stripped_text = stripped_text[:-len(separator)].strip()
    
    return stripped_text


@torch.inference_mode()
def generate_behavior_batch(
    model,
    tokenizer,
    image_processor,
    image_paths: List[str],
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> List[str]:
    """
    批量生成行为分析（真正的批处理）。
    
    参数:
        model: LLaVA 模型
        tokenizer: 分词器
        image_processor: 图像处理器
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
    
    # 加载所有图片
    images = []
    image_sizes = []
    valid_indices = []
    
    for idx, image_path in enumerate(image_paths):
        try:
            image = load_image(image_path)
            images.append(image)
            image_sizes.append(image.size)
            valid_indices.append(idx)
        except Exception as e:
            print(f"  警告: 无法加载图片 {image_path}: {e}")
            continue
    
    if not images:
        return [""] * len(image_paths)
    
    # 批量处理图片
    image_tensor = process_images(
        images,
        image_processor,
        model.config,
    )
    dtype = torch.float16 if model_device.type == "cuda" else torch.float32
    image_tensor = image_tensor.to(model_device, dtype=dtype)
    
    # 构建所有对话模板和 prompt
    conversations = []
    full_prompts = []
    
    for _ in images:
        full_prompt, conversation = build_conversation(prompt_text, model.config)
        full_prompts.append(full_prompt)
        conversations.append(conversation)
    
    # 批量 tokenize
    input_ids_list = []
    
    for full_prompt in full_prompts:
        token_ids = tokenizer_image_token(
            full_prompt,
            tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        )
        input_ids_list.append(token_ids)
    
    # Padding input_ids
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    
    input_ids = pad_sequence(
        input_ids_list,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).to(model_device)
    
    # 批量生成
    try:
        output_ids = call_llava_generate(
            model,
            input_ids,
            images=image_tensor,
            image_sizes=image_sizes,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        
        # 解码所有结果
        results = []
        for i, output_id in enumerate(output_ids):
            full_text = tokenizer.decode(output_id, skip_special_tokens=True).strip()
            cleaned_text = post_process_output(
                full_text,
                prompt_text,
                conversations[i],
            )
            results.append(cleaned_text)
        
        # 为无效的图片路径填充空字符串
        final_results = [""] * len(image_paths)
        for valid_idx, result in zip(valid_indices, results):
            final_results[valid_idx] = result
        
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
                    tokenizer=tokenizer,
                    image_processor=image_processor,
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
    tokenizer,
    image_processor,
    image_path: str,
    prompt_text: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    """
    单个样本生成行为分析（回退方案）。
    
    参数:
        model: LLaVA 模型
        tokenizer: 分词器
        image_processor: 图像处理器
        image_path: 图片路径
        prompt_text: 文本提示
        max_new_tokens: 最大生成 token 数
        temperature: 温度参数
        top_p: top_p 参数
    
    返回:
        生成的文本
    """
    model_device = next(model.parameters()).device
    
    # 加载图片
    image = load_image(image_path)
    
    # 构建对话
    full_prompt, conversation = build_conversation(prompt_text, model.config)
    
    # 处理图片
    image_tensor = process_images(
        [image],
        image_processor,
        model.config,
    ).to(
        model_device,
        dtype=torch.float16 if model_device.type == "cuda" else torch.float32,
    )
    
    # Tokenize
    input_ids = tokenizer_image_token(
        full_prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(model_device)
    
    # 生成
    output_ids = call_llava_generate(
        model,
        input_ids,
        images=image_tensor,
        image_sizes=[image.size],
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )
    
    # 解码并后处理
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    cleaned_text = post_process_output(full_text, prompt_text, conversation)
    
    return cleaned_text


def main():
    """主函数。"""
    parser = argparse.ArgumentParser(description="批量调用 LLaVA 进行行为分析")
    
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="输入 JSON 文件路径（包含图片路径）"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/liuhaotian__llava-v1.5-7b",
        help="LLaVA 模型路径"
    )
    parser.add_argument(
        "--model_base",
        type=str,
        default=None,
        help="模型基础路径（用于 LoRA 等）"
    )
    parser.add_argument(
        "--lora_no_merge",
        action="store_true",
        help=(
            "SFT 目录含 non_lora_trainables.bin 时用 Peft 运行时加载（不 merge）；需 --model_base"
        ),
    )
    parser.add_argument(
        "--lora_adapter_only",
        action="store_true",
        help=(
            "DPO 等仅 adapter 权重：从 --model_base 加载完整 LLaVA，再挂 --model_path 的 Peft；"
            "未指定时若检测到无 non_lora_trainables.bin 会自动启用"
        ),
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
        "--image_path_rewrite_from",
        type=str,
        default=None,
        help="可选：将图片路径中此前缀替换为 --image_path_rewrite_to（须与后者同时指定）",
    )
    parser.add_argument(
        "--image_path_rewrite_to",
        type=str,
        default=None,
        help="可选：路径重写后的前缀，与 --image_path_rewrite_from 成对使用",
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
        "--conv_mode",
        type=str,
        default=None,
        help="对话模式（默认自动推断）"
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

    rewrite_from_arg = args.image_path_rewrite_from
    rewrite_to_arg = args.image_path_rewrite_to
    if (rewrite_from_arg is None) ^ (rewrite_to_arg is None):
        raise ValueError(
            "必须同时提供 --image_path_rewrite_from 与 --image_path_rewrite_to，或两者都不提供。"
        )
    if rewrite_from_arg is not None and not str(rewrite_from_arg).strip():
        raise ValueError("--image_path_rewrite_from 不能为空。")
    
    # 创建输出目录
    output_dir = ensure_dir(args.output_dir)
    output_jsonl = os.path.join(output_dir, "llava_results.jsonl")
    
    # 读取输入数据
    print(f"正在读取输入文件: {args.input_json}")
    items = read_items(args.input_json)
    
    if args.limit and args.limit > 0:
        items = items[:args.limit]
        print(f"限制处理数量为: {args.limit}")
    
    print(f"共 {len(items)} 个样本需要处理")

    use_adapter_only = args.lora_adapter_only or should_use_lora_adapter_only(
        args.model_path, args.model_base
    )
    if (args.lora_no_merge or use_adapter_only) and not args.model_base:
        raise ValueError("加载 LoRA 时必须提供 --model_base（完整 LLaVA 基座路径）。")
    if args.lora_no_merge and use_adapter_only:
        raise ValueError("--lora_no_merge 与 --lora_adapter_only 请勿同时使用。")

    # 加载模型
    print(f"正在加载模型: {args.model_path}")
    disable_torch_init()

    try:
        if use_adapter_only:
            tokenizer, model, image_processor, context_len = load_llava_lora_adapter_only(
                args.model_path,
                args.model_base,
                args.device,
            )
            print(f"已 adapter-only 加载 Peft（基座+adapter），ctx≈{context_len}")
        elif args.lora_no_merge:
            tokenizer, model, image_processor, context_len = load_llava_lora_peft_runtime(
                args.model_path,
                args.model_base,
                args.device,
            )
            print(f"已使用 Peft 运行时加载 LoRA（未合并），上下文长度参考: {context_len}")
        else:
            model_name = get_model_name_from_path(args.model_path)
            tokenizer, model, image_processor, context_len = load_pretrained_model(
                args.model_path,
                args.model_base,
                model_name,
                device_map="auto" if args.device.startswith("cuda") else None,
            )
    except Exception as exc:
        raise RuntimeError(f"模型加载失败: {exc}") from exc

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
                    image_path = rewrite_image_path_if_configured(
                        image_path,
                        rewrite_from_arg,
                        rewrite_to_arg,
                    )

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
                        tokenizer=tokenizer,
                        image_processor=image_processor,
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

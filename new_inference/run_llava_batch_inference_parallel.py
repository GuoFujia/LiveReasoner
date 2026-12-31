#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLaVA baseline 多 GPU 并行推理脚本。

与 Qwen2.5 结构一致，目录均在 new_inference 下：
  - run_llava_single_inference.py      单样本推理
  - run_llava_batch_inference.py       单进程批量推理
  - run_llava_batch_inference_parallel.py  多 GPU 并行（本脚本，内部调用 batch 脚本）

用法：
  # 加载 LLaVA baseline 模型进行推理
  python ./new_inference/run_llava_batch_inference_parallel.py \
    --input_json ./data/label/chicken_part/test/chicken_test_samples_all.json \
    --model_path ./models/liuhaotian__llava-v1.5-7b \
    --output_dir ./data/eval_data/new_inference/baseline/llava_baseline_infer_chicken_all \
    --animal chicken \
    --batch_size 4 \
    --gpus 0,1,2,3 \
    --num_processes 4

  # 加载 LLaVA 微调（无检索）模型
  python run_llava_batch_inference_parallel.py \
    --input_json /path/to/test.json \
    --model_path /path/to/llava-v1.5-7b-task-lora-v1-pig-all \
    --model_base ./models/liuhaotian__llava-v1.5-7b \
    --output_dir /path/to/output \
    --animal pig \
    --batch_size 4 \
    --gpus 0,1,2 \
    --num_processes 3

  # Cow 测试集 + 合并后的 new_work 权重（与 baseline/llava_baseline_infer_cow_all 并排：见 baseline/new_work/）
  python new_inference/run_llava_batch_inference_parallel.py \
    --input_json ./data/label/cow_part/test/cow_test_samples_all.json \
    --model_path ./MODEL/Structure_SFT_MODEL/LLaVA-baseline/checkpoint/llava-v1.5-7b-cow-lora-merged \
    --output_dir ./data/eval_data/new_inference/baseline/new_work/llava_infer_cow_merge \
    --animal cow \
    --batch_size 4 \
    --gpus 0,1,2,3 \
    --num_processes 4 \
    --merge_results \
    --image_path_rewrite_from . \
    --image_path_rewrite_to .
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any

def read_items(input_json: str) -> List[Dict[str, Any]]:
    """
    读取输入样本。
    
    参数:
        input_json: JSON 文件路径
    
    返回:
        样本列表
    """
    with open(input_json, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("data", "items", "samples", "records"):
            value = data.get(key)
            if isinstance(value, list):
                return value

        collected_items = [value for value in data.values() if isinstance(value, dict)]
        if collected_items:
            return collected_items

    raise ValueError(f"不支持的 JSON 格式: {input_json}")


def split_items(items: List[Dict[str, Any]], num_splits: int) -> List[List[Dict[str, Any]]]:
    """
    将items均分成num_splits份。
    
    参数:
        items: 样本列表
        num_splits: 分割数量
    
    返回:
        分割后的列表
    """
    total = len(items)
    items_per_split = total // num_splits
    remainder = total % num_splits

    splits = []
    start_idx = 0
    
    for i in range(num_splits):
        # 前面的进程多分配一个（如果有余数）
        end_idx = start_idx + items_per_split + (1 if i < remainder else 0)
        splits.append(items[start_idx:end_idx])
        start_idx = end_idx

    return splits


def save_split_file(items: List[Dict[str, Any]], output_path: str) -> None:
    """
    保存分割后的数据到文件。
    
    参数:
        items: 样本列表
        output_path: 输出文件路径
    """
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def build_output_dir(base_output_dir: str, process_id: int) -> str:
    """
    构造每个进程的输出目录。
    
    参数:
        base_output_dir: 基础输出目录
        process_id: 进程ID
    
    返回:
        输出目录路径
    """
    output_dir = os.path.join(base_output_dir, f"process_{process_id}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir


def build_output_path(output_dir: str) -> str:
    """
    构造输出文件路径。
    
    参数:
        output_dir: 输出目录
    
    返回:
        输出文件路径
    """
    file_name = "llava_results.jsonl"
    output_path = os.path.join(output_dir, file_name)
    return output_path


def merge_results(output_dir: str, num_processes: int, final_output_path: str) -> None:
    """
    合并所有进程的输出结果。
    
    参数:
        output_dir: 输出目录
        num_processes: 进程数量
        final_output_path: 最终输出文件路径
    """
    print(f"\n合并结果文件...")
    
    all_results = []
    
    for process_id in range(num_processes):
        process_output_dir = build_output_dir(output_dir, process_id)
        output_file = build_output_path(process_output_dir)
        
        if not os.path.exists(output_file):
            print(f"  警告: 进程 {process_id} 的输出文件不存在: {output_file}")
            continue
        
        print(f"  读取进程 {process_id} 的结果: {output_file}")
        
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        result = json.loads(line)
                        all_results.append(result)
                    except json.JSONDecodeError as e:
                        print(f"    警告: 无法解析行: {e}")
                        continue
    
    # 按 index 排序
    all_results.sort(key=lambda x: x.get("index", 0))
    
    # 保存合并后的结果
    print(f"  保存合并结果到: {final_output_path}")
    with open(final_output_path, "w", encoding="utf-8") as f:
        for result in all_results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    
    print(f"  合并完成，共 {len(all_results)} 条结果")


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。
    
    返回:
        参数对象
    """
    parser = argparse.ArgumentParser(
        description="多GPU并行推理脚本",
    )

    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="输入 JSON 文件路径",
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
        "--lora_no_merge",
        action="store_true",
        help="传给 batch 脚本：SFT 含 non_lora 的 Peft 加载（不 merge），需 --model_base",
    )

    parser.add_argument(
        "--lora_adapter_only",
        action="store_true",
        help="传给 batch 脚本：DPO 等仅 adapter（基座+Peft）；未指定时 batch 端可自动检测",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/eval_data",
        help="输出目录",
    )

    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3",
        help="使用的GPU ID列表，逗号分隔，例如 '0,1,2,3'",
    )

    parser.add_argument(
        "--num_processes",
        type=int,
        default=4,
        help="并行进程数，默认 4",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=24,
        help="每个进程的批处理大小",
    )

    parser.add_argument(
        "--image_key",
        type=str,
        default="image",
        help="输入 JSON 中的图片字段名，默认 image",
    )

    parser.add_argument(
        "--image_path_rewrite_from",
        type=str,
        default=None,
        help="可选：与子进程 batch 脚本相同，路径前缀重写（须与 rewrite_to 同时指定）",
    )

    parser.add_argument(
        "--image_path_rewrite_to",
        type=str,
        default=None,
        help="可选：路径重写后的前缀",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="生成的最大 token 数",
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
        help="top_p 采样阈值",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="限制处理的样本数量（0 表示不限制）",
    )

    parser.add_argument(
        "--animal",
        type=str,
        required=True,
        choices=["chicken", "cow", "pig", "sheep"],
        help="动物物种（chicken, cow, pig, sheep）"
    )

    parser.add_argument(
        "--merge_results",
        action="store_true",
        help="是否合并所有进程的结果到一个文件",
    )

    args = parser.parse_args()
    return args


def main() -> None:
    """主函数。"""
    args = parse_args()

    rf_r = args.image_path_rewrite_from
    rt_r = args.image_path_rewrite_to
    if (rf_r is None) ^ (rt_r is None):
        raise ValueError(
            "必须同时提供 --image_path_rewrite_from 与 --image_path_rewrite_to，或两者都不提供。"
        )
    if rf_r is not None and not str(rf_r).strip():
        raise ValueError("--image_path_rewrite_from 不能为空。")

    # 读取输入数据
    print(f"读取输入文件: {args.input_json}")
    items = read_items(args.input_json)
    total_items = len(items)
    print(f"总共 {total_items} 条数据")

    # 限制样本数量
    if args.limit and args.limit > 0:
        items = items[:args.limit]
        print(f"限制处理数量为: {args.limit}")
        total_items = len(items)

    # 解析GPU列表
    gpu_list = [g.strip() for g in args.gpus.split(",")]
    num_processes = min(args.num_processes, len(gpu_list))
    if num_processes < len(gpu_list):
        gpu_list = gpu_list[:num_processes]
    
    print(f"使用 {num_processes} 个进程，GPU: {gpu_list}")

    # 分割数据
    print(f"\n将数据均分成 {num_processes} 份...")
    splits = split_items(items, num_processes)
    for i, split in enumerate(splits):
        print(f"  进程 {i}: {len(split)} 条数据")

    # 创建临时目录存储分割后的文件
    temp_dir = tempfile.mkdtemp(prefix="llava_parallel_")
    print(f"\n临时文件目录: {temp_dir}")

    # 保存分割后的文件
    split_files = []
    for i, split in enumerate(splits):
        split_file = os.path.join(temp_dir, f"split_{i}.json")
        save_split_file(split, split_file)
        split_files.append(split_file)
        print(f"  保存进程 {i} 的数据到: {split_file}")

    # 构建基础命令脚本路径
    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "run_llava_batch_inference.py"
    )

    # 启动进程
    processes = []
    print(f"\n启动 {num_processes} 个进程...")
    
    for process_id in range(num_processes):
        gpu_id = gpu_list[process_id]
        split_file = split_files[process_id]
        process_output_dir = build_output_dir(args.output_dir, process_id)

        # 构建命令
        cmd = [
            sys.executable,
            script_path,
            "--input_json", split_file,
            "--model_path", args.model_path,
            "--output_dir", process_output_dir,
            "--batch_size", str(args.batch_size),
            "--max_new_tokens", str(args.max_new_tokens),
            "--temperature", str(args.temperature),
            "--top_p", str(args.top_p),
            "--image_key", args.image_key,
            "--progress_prefix", f"GPU{gpu_id}",
            "--device", "cuda:0",  # 子进程内仅可见当前 GPU，对应 cuda:0
        ]

        if args.model_base:
            cmd.extend(["--model_base", args.model_base])

        if args.lora_adapter_only:
            cmd.append("--lora_adapter_only")
        elif args.lora_no_merge:
            cmd.append("--lora_no_merge")

        if rf_r is not None and rt_r is not None:
            cmd.extend(
                [
                    "--image_path_rewrite_from",
                    rf_r,
                    "--image_path_rewrite_to",
                    rt_r,
                ]
            )

        cmd.extend(["--animal", args.animal])

        # 设置环境变量
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id

        # 启动进程（不重定向输出，让子进程自己的进度条直接打印到终端）
        print(f"  启动进程 {process_id} (GPU {gpu_id}):")
        print(f"    输入: {split_file}")
        print(f"    输出目录: {process_output_dir}")
        
        process = subprocess.Popen(
            cmd,
            env=env,
        )
        processes.append((process_id, process))

    # 等待所有进程完成
    print(f"\n等待所有进程完成...")
    
    success_count = 0
    for process_id, process in processes:
        process.wait()
        
        if process.returncode == 0:
            success_count += 1
            process_output_dir = build_output_dir(args.output_dir, process_id)
            output_file = build_output_path(process_output_dir)
            
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                print(f"✓ 进程 {process_id} 完成，输出: {output_file} ({file_size:,} 字节)")
            else:
                print(f"⚠ 进程 {process_id} 完成，但未找到输出文件: {output_file}")
        else:
            print(f"✗ 进程 {process_id} 失败 (返回码: {process.returncode})")

    # 合并结果（如果启用）
    if args.merge_results and success_count == num_processes:
        final_output_path = os.path.join(args.output_dir, "llava_results_merged.jsonl")
        merge_results(args.output_dir, num_processes, final_output_path)

    # 清理临时文件
    print(f"\n清理临时文件...")
    try:
        shutil.rmtree(temp_dir)
        print(f"✓ 已删除临时目录: {temp_dir}")
    except Exception as e:
        print(f"⚠ 删除临时目录失败: {e}")
        print(f"  临时目录位置: {temp_dir}")

    print(f"\n所有进程已完成！")
    print(f"成功: {success_count}/{num_processes}")
    print(f"输出文件在: {args.output_dir}")
    
    for process_id in range(num_processes):
        process_output_dir = build_output_dir(args.output_dir, process_id)
        output_file = build_output_path(process_output_dir)
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            print(f"  进程 {process_id}: {output_file} ({file_size:,} 字节)")
    
    if args.merge_results and success_count == num_processes:
        final_output_path = os.path.join(args.output_dir, "llava_results_merged.jsonl")
        if os.path.exists(final_output_path):
            file_size = os.path.getsize(final_output_path)
            print(f"  合并结果: {final_output_path} ({file_size:,} 字节)")


if __name__ == "__main__":
    main()


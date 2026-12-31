#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InternVL baseline 多 GPU 并行推理脚本。

与 LLaVA/Qwen 结构一致，目录均在 new_inference 下：
  - run_internvl_single_inference.py      单样本推理
  - run_internvl_batch_inference.py       单进程批量推理
  - run_internvl_batch_inference_parallel.py  多 GPU 并行（本脚本，内部调用 batch 脚本）

用法：
  # InternVL baseline（如 InternVL3-2B）
  python ./new_inference/run_internvl_batch_inference_parallel.py \\
    --input_json ./data/label/chicken_part/test/chicken_test_samples_all.json \\
    --model_path ./models/OpenGVLab__InternVL3-2B \\
    --output_dir ./data/eval_data/new_inference/baseline/internvl_baseline_infer_chicken_all \\
    --animal chicken \\
    --batch_size 4 \\
    --gpus 0,1,2,3 \\
    --num_processes 4
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List


def read_items(input_json: str) -> List[Dict[str, Any]]:
    """读取输入 JSON，返回样本列表。"""
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "items", "samples", "records"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        collected = [v for v in data.values() if isinstance(v, dict)]
        if collected:
            return collected
    raise ValueError(f"不支持的 JSON 格式: {input_json}")


def split_items(items: List[Dict[str, Any]], num_splits: int) -> List[List[Dict[str, Any]]]:
    """将样本均分为 num_splits 份。"""
    total = len(items)
    per_split = total // num_splits
    remainder = total % num_splits
    splits = []
    start = 0
    for i in range(num_splits):
        end = start + per_split + (1 if i < remainder else 0)
        splits.append(items[start:end])
        start = end
    return splits


def save_split_file(items: List[Dict[str, Any]], output_path: str) -> None:
    """保存分割后的样本到 JSON 文件。"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def build_output_dir(base_output_dir: str, process_id: int) -> str:
    """每个进程的输出子目录。"""
    output_dir = os.path.join(base_output_dir, f"process_{process_id}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir


def build_output_path(output_dir: str) -> str:
    """进程输出 JSONL 路径（与 batch 脚本输出文件名一致）。"""
    return os.path.join(output_dir, "internvl_results.jsonl")


def merge_results(output_dir: str, num_processes: int, final_output_path: str) -> None:
    """合并各进程的 internvl_results.jsonl 到最终文件。"""
    print("\n合并结果文件...")
    all_results = []
    for process_id in range(num_processes):
        process_dir = build_output_dir(output_dir, process_id)
        output_file = build_output_path(process_dir)
        if not os.path.exists(output_file):
            print(f"  警告: 进程 {process_id} 输出不存在: {output_file}")
            continue
        print(f"  读取进程 {process_id}: {output_file}")
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_results.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"    警告: 解析行失败: {e}")
    all_results.sort(key=lambda x: x.get("index", 0))
    with open(final_output_path, "w", encoding="utf-8") as f:
        for rec in all_results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  合并完成，共 {len(all_results)} 条，保存到: {final_output_path}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="InternVL 多 GPU 并行 baseline 推理")
    parser.add_argument("--input_json", type=str, required=True, help="输入 JSON 路径")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/OpenGVLab__InternVL3-2B",
        help="InternVL 模型目录",
    )
    parser.add_argument("--output_dir", type=str, default="./data/eval_data", help="输出目录")
    parser.add_argument("--gpus", type=str, default="0,1,2,3", help="GPU ID 列表，逗号分隔")
    parser.add_argument("--num_processes", type=int, default=4, help="并行进程数")
    parser.add_argument("--batch_size", type=int, default=24, help="每进程批大小")
    parser.add_argument("--image_key", type=str, default="image", help="图片字段名")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.2, help="温度")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="重复惩罚")
    parser.add_argument("--no_sample", action="store_true", help="贪婪解码")
    parser.add_argument("--limit", type=int, default=0, help="限制样本数（0 不限制）")
    parser.add_argument("--animal", type=str, required=True, choices=["chicken", "cow", "pig", "sheep"], help="动物物种")
    parser.add_argument("--merge_results", action="store_true", help="是否合并各进程结果为一份 JSONL")
    parser.add_argument("--input_size", type=int, default=448, help="图像预处理边长")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"读取输入: {args.input_json}")
    items = read_items(args.input_json)
    if args.limit and args.limit > 0:
        items = items[: args.limit]
        print(f"限制处理数量: {args.limit}")
    print(f"共 {len(items)} 条")

    gpu_list = [g.strip() for g in args.gpus.split(",")]
    num_processes = min(args.num_processes, len(gpu_list))
    gpu_list = gpu_list[:num_processes]
    print(f"使用 {num_processes} 个进程，GPU: {gpu_list}")

    splits = split_items(items, num_processes)
    for i, sp in enumerate(splits):
        print(f"  进程 {i}: {len(sp)} 条")

    temp_dir = tempfile.mkdtemp(prefix="internvl_parallel_")
    print(f"\n临时目录: {temp_dir}")
    split_files = []
    for i, sp in enumerate(splits):
        path = os.path.join(temp_dir, f"split_{i}.json")
        save_split_file(sp, path)
        split_files.append(path)

    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "run_internvl_batch_inference.py",
    )

    processes = []
    print("\n启动进程...")
    for process_id in range(num_processes):
        gpu_id = gpu_list[process_id]
        split_file = split_files[process_id]
        process_output_dir = build_output_dir(args.output_dir, process_id)
        cmd = [
            sys.executable,
            script_path,
            "--input_json", split_file,
            "--model_path", args.model_path,
            "--output_dir", process_output_dir,
            "--batch_size", str(args.batch_size),
            "--max_new_tokens", str(args.max_new_tokens),
            "--temperature", str(args.temperature),
            "--repetition_penalty", str(args.repetition_penalty),
            "--image_key", args.image_key,
            "--progress_prefix", f"GPU{gpu_id}",
            "--device", "cuda:0",
            "--animal", args.animal,
            "--input_size", str(args.input_size),
        ]
        if args.no_sample:
            cmd.append("--no_sample")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        print(f"  进程 {process_id} (GPU {gpu_id}): 输入 {split_file} -> {process_output_dir}")
        processes.append((process_id, subprocess.Popen(cmd, env=env)))

    print("\n等待所有进程完成...")
    success_count = 0
    for process_id, proc in processes:
        proc.wait()
        if proc.returncode == 0:
            success_count += 1
            out_file = build_output_path(build_output_dir(args.output_dir, process_id))
            if os.path.exists(out_file):
                print(f"✓ 进程 {process_id} 完成: {out_file}")
            else:
                print(f"⚠ 进程 {process_id} 完成但未找到输出: {out_file}")
        else:
            print(f"✗ 进程 {process_id} 失败 (返回码 {proc.returncode})")

    if args.merge_results and success_count == num_processes:
        final_path = os.path.join(args.output_dir, "internvl_results_merged.jsonl")
        merge_results(args.output_dir, num_processes, final_path)

    try:
        shutil.rmtree(temp_dir)
        print(f"\n已清理临时目录: {temp_dir}")
    except Exception as e:
        print(f"\n清理临时目录失败: {e}")

    print(f"\n全部完成，成功: {success_count}/{num_processes}，输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()

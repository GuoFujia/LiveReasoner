#!/usr/bin/env python3
"""Portable, single-image SFT -> DPO inference using the confirmed adapter order."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare(config_path):
    config_path = Path(config_path).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    base = config_path.parent.parent.parent
    def local_path(value):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = base / path
        if not path.is_dir():
            raise ValueError('Missing local model/adapter directory: ' + str(path))
        return str(path.resolve())
    model = local_path(config['model_name_or_path'])
    adapters = config['adapter_name_or_path']
    if not isinstance(adapters, list) or len(adapters) != 2:
        raise ValueError('Expected two adapters in order: [SFT, DPO].')
    adapters = [local_path(path) for path in adapters]
    for adapter in adapters:
        directory = Path(adapter)
        if not (directory / 'adapter_config.json').is_file():
            raise ValueError('Missing adapter_config.json: ' + adapter)
        if not any((directory / name).is_file() for name in ('adapter_model.safetensors', 'adapter_model.bin')):
            raise ValueError('Missing adapter weights: ' + adapter)
    return dict(model_name_or_path=model, template=config['template'],
                adapter_name_or_path=','.join(adapters), finetuning_type='lora',
                infer_backend='huggingface', trust_remote_code=True, infer_dtype='bfloat16')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='JSON config under configs/inference/. Relative paths resolve from its repository root (three parent levels).')
    parser.add_argument('--image', required=True)
    parser.add_argument('--prompt', required=True, help='Exact prompt to run; no implicit changes to the evaluation protocol.')
    parser.add_argument('--output', default='outputs/prediction.json')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--image-max-pixels', type=int, default=50176, help='Explicit preprocessing budget; set to match your evaluation protocol.')
    parser.add_argument('--dry-run', action='store_true', help='Validate local paths and adapter files without importing GPU libraries.')
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.image_max_pixels <= 0:
        parser.error('Token and image pixel limits must be positive.')
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error('Require temperature >= 0 and 0 < top-p <= 1.')
    image = Path(args.image).expanduser().resolve()
    if not image.is_file():
        parser.error('Image file does not exist.')
    try:
        options = prepare(args.config)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    options['image_max_pixels'] = args.image_max_pixels
    if args.dry_run:
        print(json.dumps(options, indent=2))
        return
    from PIL import Image
    from llamafactory.chat import ChatModel
    model = ChatModel(options)
    with Image.open(image) as opened:
        picture = opened.convert('RGB')
    prompt = args.prompt if '<image>' in args.prompt else '<image>\n' + args.prompt
    responses = model.chat([dict(role='user', content=prompt)], images=[picture],
                           max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                           top_p=args.top_p, do_sample=args.temperature > 0)
    result = dict(image=str(image), prompt=prompt,
                  generated_text=[item.response_text for item in responses],
                  generation=dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                  top_p=args.top_p, image_max_pixels=args.image_max_pixels))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved: ' + str(target))


if __name__ == '__main__':
    main()

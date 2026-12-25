"""Prepare the exact weights used in production. Never load training artifacts."""
import hashlib
import os
import subprocess
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '90')
ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'models'
REPOS = {
    'pranjal-pravesh/mobilebert-finetuned-actionable': '4eecc1d2af8ed06a9aef51f63e22249ba3f369fe',
    'pranjal-pravesh/mobilebert-finetuned-contextable': '7d91321c06a57edace15ad6e0ee17264b7659bb3',
    'Systran/faster-whisper-base': 'ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66',
    'sentence-transformers/all-MiniLM-L6-v2': 'main',
}


def kokoro():
    MODELS.mkdir(exist_ok=True)
    for name, size in [('kokoro-v1.0.int8.onnx', 92361271), ('voices-v1.0.bin', 28214398)]:
        output = MODELS / name
        if not output.exists():
            tmp = output.with_suffix('.partial')
            url = f'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{name}'
            subprocess.run(['curl', '-fsSL', '--retry', '3', '-C', '-', '-o', str(tmp), url], check=True)
            if tmp.stat().st_size != size:
                raise ValueError(f'Unexpected size for {name}')
            tmp.replace(output)
        expected = {'kokoro-v1.0.int8.onnx': '6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb',
                    'voices-v1.0.bin': 'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d'}
        with output.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected[name]:
                raise ValueError(f'Checksum failed for {name}')
        print(name, 'verified', flush=True)


def hugging_face(only=None):
    from huggingface_hub import snapshot_download
    for repo, revision in REPOS.items():
        if only and only not in repo:
            continue
        print('Checking', repo, flush=True)
        files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt',
                 'special_tokens_map.json', 'model.safetensors']
        if repo.startswith('Systran'):
            files = ['config.json', 'tokenizer.json', 'vocabulary.txt', 'model.bin']
        if revision == 'main':
            try:
                cache = snapshot_download(repo, local_files_only=True)
                if all((Path(cache)/name).is_file() for name in files):
                    continue
            except FileNotFoundError:
                pass
        cache = Path(snapshot_download(repo, revision=revision, allow_patterns=files, max_workers=3))
        if revision != 'main':
            ref = cache.parents[1] / 'refs' / 'main'
            if not ref.exists():
                ref.parent.mkdir(exist_ok=True)
                ref.write_text(revision)


if __name__ == '__main__':
    import sys
    if '--hf' not in sys.argv:
        kokoro()
    if '--kokoro' not in sys.argv:
        hugging_face(sys.argv[2] if len(sys.argv) > 2 else None)

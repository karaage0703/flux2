# DGX Spark で FLUX.2 を動かす

DGX Spark (ARM64) で FLUX.2 を uv を使ってセットアップする方法を説明します。

## 動作環境

- NVIDIA DGX Spark (Grace Hopper / GB10)
- CUDA 12.9 以上
- Python 3.10 - 3.12
- uv (Python パッケージマネージャー)

## セットアップ

### 1. pyproject.toml の設定

DGX Spark で PyTorch を GPU 対応でインストールするには、`pyproject.toml` に以下の設定を追加します：

```toml
[[tool.uv.index]]
name = "pytorch-cu129"
url = "https://download.pytorch.org/whl/cu129"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu129" }
torchvision = { index = "pytorch-cu129" }
```

この設定により、uv が自動的に CUDA 12.9 対応の PyTorch wheel をインストールします。

### 2. 環境構築

```bash
# 仮想環境を作成
uv venv

# 仮想環境を有効化
source .venv/bin/activate

# 依存関係をインストール
uv sync
```

### 3. PyTorch の確認

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

`CUDA available: True` が表示されれば成功です。

## 実行方法

### 方法1: 4bit 量子化版（推奨）

DGX Spark の共有メモリ構成では、フルモデルはメモリ不足になる可能性があります。
diffusers の 4bit 量子化版を使用することを推奨します。

```bash
# diffusers と bitsandbytes をインストール
uv pip install "git+https://github.com/huggingface/diffusers.git" bitsandbytes accelerate

# サンプルスクリプトを実行
python scripts/flux2_4bit.py
```

`scripts/flux2_4bit.py` の内容：

```python
"""FLUX.2 4bit quantized version using diffusers with remote text encoder"""
import torch
from diffusers import Flux2Pipeline
from huggingface_hub import get_token
import requests
import io

repo_id = "diffusers/FLUX.2-dev-bnb-4bit"
device = "cuda:0"
torch_dtype = torch.bfloat16

def remote_text_encoder(prompts):
    """Use HuggingFace remote text encoder service"""
    response = requests.post(
        "https://remote-text-encoder-flux-2.huggingface.co/predict",
        json={"prompt": prompts},
        headers={
            "Authorization": f"Bearer {get_token()}",
            "Content-Type": "application/json"
        }
    )
    prompt_embeds = torch.load(io.BytesIO(response.content))
    return prompt_embeds.to(device)

print("Loading 4-bit quantized FLUX.2 model (without text encoder)...")
pipe = Flux2Pipeline.from_pretrained(
    repo_id, text_encoder=None, torch_dtype=torch_dtype
).to(device)

prompt = "a cat sitting on a chair, photorealistic"

print(f"Getting text embeddings from remote encoder...")
prompt_embeds = remote_text_encoder(prompt)

print(f"Generating image with prompt: {prompt}")
image = pipe(
    prompt_embeds=prompt_embeds,
    generator=torch.Generator(device=device).manual_seed(42),
    num_inference_steps=28,
    guidance_scale=4,
).images[0]

image.save("output/flux2_4bit_output.png")
print("Saved to output/flux2_4bit_output.png")
```

### 方法2: 公式 CLI（CPU オフロード付き）

メモリに余裕がある場合は、公式 CLI を CPU オフロード付きで実行できます：

```bash
export PYTHONPATH=src
python scripts/cli.py --cpu_offloading True
```

## 注意事項

### CUDA Capability の警告について

DGX Spark の GB10 GPU は CUDA capability 12.1 ですが、現在の PyTorch (2.9.x) は capability 8.0-12.0 をサポートしています。警告が表示されますが、動作には問題ありません：

```
UserWarning: Found GPU0 NVIDIA GB10 which is of cuda capability 12.1.
Minimum and Maximum cuda capability supported by this version of PyTorch is (8.0) - (12.0)
```

### メモリについて

- DGX Spark は Grace CPU と Hopper GPU が共有メモリ構成です
- フルモデル（約65GB）をロードすると OOM (Out of Memory) になる可能性があります
- 4bit 量子化版（約18GB VRAM）を推奨します

## パフォーマンス

4bit 量子化版での実行時間の目安（28ステップ）：

- モデルロード: 約2分
- 画像生成: 約2分40秒（約5.8秒/ステップ）

## 参考リンク

- [FLUX.2 公式リポジトリ](https://github.com/black-forest-labs/flux)
- [diffusers FLUX.2 量子化ガイド](https://huggingface.co/blog/flux2)
- [DGX Spark での PyTorch セットアップ](https://zenn.dev/karaage0703/articles/985ddbd8fa15d3)

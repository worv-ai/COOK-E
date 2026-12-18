# VLA policy servers

The VLA robots of COOK-E talk to a GPU policy server over `POST /act`. This folder holds the servers for the two
models the paper used. Each runs in its own environment (Python 3.12, CUDA 12.9, one H100).

| Backend | Model | Revision |
|---|---|---|
| MolmoAct 2 | `allenai/MolmoAct2-BimanualYAM` | `8dcbed66f2380e4393189c303ea72488eb9e63c2` |
| π0.5 | `helen9975/pi05-molmoact-yam` | `6b50a13e959a6e4668d94df083056b6c6753f6bc` |
| π0.5 tokenizer | `google/paligemma-3b-pt-224` (tokenizer files only) | `35e4f46485b4d07967e7e9935bc3786aad50687c` |

## Set up

```sh
# MolmoAct 2
uv venv --python 3.12.13 .venv-molmoact2
uv pip install --python .venv-molmoact2/bin/python -c requirements/molmoact2-cu129.txt torch==2.13.0 torchvision --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu129
uv pip install --python .venv-molmoact2/bin/python -c requirements/molmoact2-cu129.txt "transformers==5.10.1" accelerate einops pillow numpy requests "huggingface_hub[cli]" \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu129
.venv-molmoact2/bin/hf download allenai/MolmoAct2-BimanualYAM --revision 8dcbed66f2380e4393189c303ea72488eb9e63c2 --local-dir models/molmoact2

# π0.5 (LeRobot)
uv venv --python 3.12.13 .venv-pi05
uv pip install --python .venv-pi05/bin/python -c requirements/pi05-cu129.txt "torch==2.13.*" "torchvision==0.28.*" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu129
uv pip install --python .venv-pi05/bin/python -c requirements/pi05-cu129.txt "lerobot[pi]==0.7.1" "torch==2.13.*" "torchvision==0.28.*" av pyarrow pandas pillow sentencepiece \
  "huggingface_hub[cli]" \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
.venv-pi05/bin/hf download helen9975/pi05-molmoact-yam --revision 6b50a13e959a6e4668d94df083056b6c6753f6bc --local-dir models/pi05-molmoact-yam
# the PaliGemma tokenizer is gated: accept its terms on Hugging Face and log in once (hf auth login)
.venv-pi05/bin/hf download google/paligemma-3b-pt-224 tokenizer.model tokenizer.json tokenizer_config.json \
  special_tokens_map.json added_tokens.json --revision 35e4f46485b4d07967e7e9935bc3786aad50687c \
  --local-dir models/paligemma-3b-pt-224-tokenizer
```

## Start a server

```sh
# MolmoAct 2 (bfloat16, as configs/benchmark/vla.yaml)
.venv-molmoact2/bin/python -I scripts/vla_servers/serve_molmoact2.py --model-dir models/molmoact2 --dtype bfloat16 --serve --port 8202
# or π0.5 as in the paper (compiled, bfloat16, offline, local tokenizer)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-pi05/bin/python -I scripts/vla_servers/serve_pi05.py \
  --model-dir models/pi05-molmoact-yam --tokenizer-dir models/paligemma-3b-pt-224-tokenizer --dtype bfloat16 --compile --smoke 1 --serve --port 8202
```

The π0.5 server needs about 8 minutes (2 to load, 6 to compile) before it answers;
`curl http://127.0.0.1:8202/health` replies once it is ready. Then point a run at it, as in the main
[README](../../README.md) ("VLA policy"):

```sh
export HRC_VLA_URL=http://127.0.0.1:8202/act
```

## Differences from the paper's environments

These server environments carry security updates over the ones of the paper's VLA runs (CUDA 12.8; torch 2.11 and
transformers 5.3 for MolmoAct 2, torch 2.10 and LeRobot 0.6.1 for π0.5). On the same inputs and seeds the float32
actions of both models are unchanged and π0.5's bfloat16 actions differ by less than 0.004 rad, but MolmoAct 2's
bfloat16 actions now follow its float32 ones and differ from the paper's bfloat16 actions by up to 1.5 rad.

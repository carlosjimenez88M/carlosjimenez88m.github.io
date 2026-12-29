#!/bin/zsh
cd "${0:A:h:h}"; source .venv/bin/activate; export HF_HOME=$PWD/hf
for i in 1 2 3 4; do python -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/Qwen2.5-7B-Instruct-4bit'))" && break; sleep 5; done
echo done

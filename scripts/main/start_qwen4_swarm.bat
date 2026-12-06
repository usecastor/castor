@echo off
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;%PATH%
cd /d D:\LLM\research\strata-opt-win\terminal
python -m serve.server --engine strata --config D:\LLM\models\qwen4\win\strata-qwen4-win-swarm2.json --host 127.0.0.1 --port 18020

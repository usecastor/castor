@echo off
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;%PATH%
cd /d D:\LLM\research\llama-qwen4-dflash2
build\bin\llama-server.exe ^
  -m D:\LLM\models\qwen4\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ^
  -md D:\LLM\models\qwen4\dflash2\DFlash2-Q4_0.gguf ^
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 18020 ^
  -ngl 99 --spec-draft-ngl 99 --lazy-mode auto ^
  -c 153600 -ctk q8_0 -ctv q8_0 --parallel 1 ^
  -t 1 -tb 12 --poll 100 -bs ^
  --spec-type draft-dflash2 --spec-draft-n-max 5 ^
  --jinja -fa on --metrics --no-webui ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# CosyVoice3 on one MetaX C550

Start a fresh Docker container from the compiler base pinned in the
[Dockerfile](Dockerfile). Map one free GPU as device 0 (both DRM nodes and
/dev/mxcd) with 16 GiB shared memory. Mount a writable directory at `/work`
and a read-only Fun-CosyVoice3-0.5B-2512 checkpoint at `/model`. Leave
`/model` empty for a first download. From the PR root run

```bash
bash examples/cosyvoice3_r11/container.sh install
bash examples/cosyvoice3_r11/container.sh prepare
MODEL_DIR=$(cat /work/results/verified-model-dir)
export MODEL_DIR
bash examples/cosyvoice3_r11/container.sh load
```

`prepare` checks all 12 required files, including the tokenizer, and both
speech export digests. It reuses a verified checkpoint or rebuilds missing
or older exports on the CPU in a new `/work/model-*` directory. It leaves
the original files unchanged. An incomplete source requires a complete
2512 checkpoint or fresh, empty mounts for the pinned ModelScope download.
Keep `MODEL_DIR` exported for synthesis and benchmarks in this shell.

Install fetches the public upstream Python engine, audio dependencies,
CosyVoice, Matcha-TTS, both operator repositories and FlagTree. It checks
package digests, compiles the MetaX backend and installs this plugin in a
virtual environment. Use a fresh container to switch revisions. The load
check prints “CosyVoice3 ready (FL TP1, 24000 Hz)” and exits before synthesis.
Use the single subcommand with the prompt and output arguments of
[the batch entry point](../cosyvoice3_c550.py) for one utterance.

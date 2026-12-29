# CosyVoice3 on one MetaX C550

Start a fresh Docker container from the compiler base pinned in the
[Dockerfile](Dockerfile). Map one free GPU as device 0 (both DRM nodes and
/dev/mxcd) with 16 GiB shared memory. Mount the full CosyVoice3-0.5B-2512
checkpoint at /model read-only if already exported. For the initial export
only, use a writable copy of the trusted original. From the PR root run

```bash
bash examples/cosyvoice3_r11/container.sh install
if [[ ! -d /model/vllm ]]; then
    bash examples/cosyvoice3_r11/container.sh export
fi
bash examples/cosyvoice3_r11/container.sh verify
bash examples/cosyvoice3_r11/container.sh load
```

Install fetches the public upstream Python engine, audio dependencies,
CosyVoice, Matcha-TTS, both operator repositories and FlagTree. It checks
package digests, compiles the MetaX backend and installs this plugin in a
virtual environment. Use a fresh container to switch revisions. The load
check prints “CosyVoice3 ready (FL TP1, 24000 Hz)” and exits before synthesis.
Use the single subcommand with the prompt and output arguments of
[the batch entry point](../cosyvoice3_c550.py) for one utterance.

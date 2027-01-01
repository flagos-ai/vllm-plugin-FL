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

## Paired coverage capture

Use the public installation above and leave the container running. This
additional test requires the MetaX native vLLM 0.28.0 image pinned in
[paired.sh](paired.sh). The vendor registry may require an authorized
login. An approved mirror or locally loaded copy can be selected through
`CV3_NATIVE_IMAGE`. The image ID is checked. Do not use the FL baseline
profile as the native control.

Use a single reserved C550, with only its two DRM devices and `/dev/mxcd`
mapped to the public container. Keep the device idle. Under its writable
`/work` mount, place the complete authorized English Seed-TTS test set in
`datasets/seedtts_testset/en` including `meta.lst` and `prompt-wavs/`.
Run the following on the Docker host. Set the correct running container
name and choose a new pair directory each time.

```bash
set -euo pipefail
cid=cosyvoice3-c550
work=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$cid")
test -d "$work"
pair="$work/pair-$(date +%Y%m%d-%H%M%S)"
tools=$(mktemp -d)
docker cp "$cid:/opt/cv3-pr/examples/cosyvoice3_r11/paired.sh" "$tools/paired.sh"
bash "$tools/paired.sh" "$cid" "$pair"
```

The host helper stages the PR, CosyVoice source and downloaded packages
from the installation in a fresh inputs directory. It launches an isolated
vendor container without FL, using the same verified model, physical
device and corpus. After the vendor process exits, it runs the FL capture
in the original container. Each side warms up 16 requests and measures
the same 16 at concurrency 16. Neither run is a throughput measurement.

Review `evidence.json`, `native/profile/` and `r11/profile/` under the pair
directory. For each reference ID, check the host thread and launch time,
correlation ID, kernel, JIT load lines and source digest. Inspect graph
roles against each side's slot count. A dispatch marker only identifies
the registered function. Look for native fallbacks, missing branches and
ambiguous launches, including the `unmatched` section. Examine embedding,
acoustic masking and sampling separately when a fused kernel has multiple
candidate IDs. A match by symbol alone is insufficient.

Edit `decisions.csv` on the host. Preserve the ID, function and digest.
Fill the last two columns with a decision (`hit`, `miss`, `mixed` or
`unknown`) and the supporting evidence or reason. Leave ID 39 unconfirmed
without a separate sampling-write marker. Continue in the same host shell.

```bash
docker exec "$cid" /opt/cv3-runtime/venv/bin/python -B \
    /opt/cv3-pr/examples/cosyvoice3_r11/compare.py check "/work/${pair##*/}" \
    | tee "$pair/coverage.json"
```

The checker rebuilds the evidence and validates the paired receipts and
the completed review. Only full hits count toward 80% of the 76 reference
IDs. It fails on incomplete or unsupported claims. The standalone
`capture.py` CSV helper checks only the single-run review format. Do not
use it as a replacement for paired validation. Keep the pair directory,
including both receipts, for audit. Audio, model files and traces belong
in the receiving environment and should not be committed.

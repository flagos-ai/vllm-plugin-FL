# MiniCPM5-2B S2 plugin submissions

This directory collects the vllm-plugin-FL changes from nine public FlagOS
S2 Track 2 PRs. The companion FlagGems checkout supplies each team's
matching operator changes. The [source manifest](sources.json) records the
original PRs, authors, pinned revisions, application bases, and patch hashes.
The companion FlagGems integration commit is
`fd75515def95138431d48b09a77ad7f0dfb73c9e`.

Each reconstruction selects one team's implementation for one platform.
Different submissions use incompatible KV layouts, scheduler policies, attention
implementations, and sampler hooks. The reconstruction preserves these paths
as separate source trees so they can be reviewed and benchmarked individually.

## Verify or reconstruct

Run from the plugin checkout with Python 3.9 or newer and Git. Provide the
paired FlagGems Git checkout. Both repositories must have the base commits
named in the manifest. Omit `--output` to verify patch hashes and applicability.
To reconstruct, choose a new output directory under an existing parent.

```sh
python submissions/minicpm5-s2/prepare.py XLANG2026 metax --flaggems ../FlagGems
python submissions/minicpm5-s2/prepare.py XLANG2026 metax --flaggems ../FlagGems --output ../xlang-c500
```

The output normally contains `FlagGems/` and `vllm-plugin-FL/`. These are
source exports without Git metadata. Use the source PR's installation instructions
for the target competition image, including any package version settings.

j2026113 uses its original platform-specific restore script and output
structure. MetaX requires `--gems-package` pointing to the parent of the
`flag_gems` package extracted from the official image. Iluvatar includes four
vLLM source overlays and requires the official installed vLLM and FlagGems
packages for the team's subsequent runtime setup. Both are described in PR
#797. Reconstruction does not launch either runtime.

Patch applicability checks are independent of GPU validation. The reconstructed
sources still need verification on the BI-V150 and C500 competition images.

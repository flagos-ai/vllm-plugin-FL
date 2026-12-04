# MiniCPM5-2B 天数 BI-V150 复现说明

本包提供最终采用的 vllm-plugin-FL 与 FlagGems 完整源码、构建脚本及复现步骤。代码在天数容器的新分支 `cdx2-tianshu-clean-release-20261102` 中整理，再导出至本地；不包含 Git 历史、个人实验目录、过往结果、模型权重、编译缓存和预打包数组。技术报告已包含在包根目录 report.pdf。

> **启动前必做：先生成预打包权重。** 本包只提供生成代码，不包含预打包数组。首次部署，或 `/dev/shm` 被清空后，必须先执行第 3 节的权重生成命令。**跳过此步骤会缺少必要权重缓冲，服务无法正常启动。** `tools/serve_tianshu.sh` 和 `vllm serve` 都不会自动生成这些文件。

> **空缓存首次启动请耐心等待。** 本包不包含内核编译缓存；首次部署，或相关缓存被清空、失效后，服务会自动进行内核 JIT 编译、预热和图捕获，启动就绪可能需要数分钟或更长。初始化仍在正常进行时，较长等待属于正常现象；请按第 5 节检查日志与健康接口，确认就绪后再运行评测。此提示不替代上面的预打包权重生成步骤。

## 1. 目录和代码来源

```text
tianshu-pack/
├── FlagGems/
├── readme.md
├── report.pdf
└── vllm-plugin-FL/
```

框架正式实现位于 `vllm-plugin-FL/vllm_fl/tianshu/`，包含默认配置、运行模块、内核和权重格式；工具位于 `vllm-plugin-FL/tools/`，原框架 benchmark 保留原样。FlagGems 保留完整源码、官方测试和构建配置。框架目录内的 `REPRODUCE.md` 与本说明相同。

版本信息和文件校验清单分别位于 `vllm-plugin-FL/SOURCE_COMMITS.json` 与 `vllm-plugin-FL/SHA256SUMS`；校验清单中的相对路径均以提交包根目录为基准。

| 项目 | 来源 |
|---|---|
| 框架指定分支 | `flagos-2026-s2`，官方祖先提交 `13eb9be69ecc5b5ca4f79c44e9ee40081eaa1bf0` |
| 已采用优化的框架基点 | `570572673ebf0228d54f911d6208f4c666162370` |
| FlagGems 官方 v5.3.5 基点 | `a7620cc191a0b42e040194622c5758b22a7a25dc` |
| 已采用算子补丁基点 | `45c82c67cb9d5a0253380141ceb25f764a46fb0b` |

FlagGems 相对官方基点只修改两个运行源码：`src/flag_gems/ops/flash_api.py`、`flash_kernel.py`。保留官方测试、文档和编译配置；个人创建的 `experiments/` 已移除。框架默认入口所需实现已迁至 `vllm_fl/tianshu/`，运行不再读取历史实验结果。

`source_manifest.json` 绑定运行源码，`vendor_abi.json` 绑定比赛镜像的关键二进制。`kernel_fingerprints.json` 只保存可执行内容与 ABI 的指纹，编译文件由本地 JIT 产生。源码移动导致的非加载 DWARF 调试路径变化不参与比较，执行代码、常量、符号及 ABI 仍须一致。

## 2. 环境

所有部署、生成、安装和 GPU 运行命令均在比赛天数容器中执行；WSL 仅保存提交材料。

| 项目 | 要求 |
|---|---|
| GPU | 单卡 Iluvatar BI-V150，32768 MiB |
| 驱动 / IX-ML | 4.5.0 / 4.4.0 |
| 系统 / Python | Ubuntu 24.04.2 LTS x86_64 / 3.12.11 |
| PyTorch | `2.10.0+corex.4.5.0` |
| vLLM | `0.24.0+empty` |
| FlagTree | `0.6.2a3+iluvatar3.6`，提供 Triton 3.6.0 |
| NumPy / Transformers | 1.26.4 / 5.14.1 |
| EvalScope | 1.11.1 |
| CPU 线程 | OMP 4，OpenBLAS 1，由默认加载器设置 |

沿用主办方 CoreX 镜像的 PyTorch、vLLM、FlagTree 与厂商库，不用 pip 升级这些组件。镜像需提供 setuptools、setuptools-scm、wheel、scikit-build-core、pybind11、ninja、cmake；完整构建声明见 `pyproject.toml`。本方案使用原厂商库和 Triton JIT，安装时 `VLLM_VENDOR=` 不构建 NVIDIA 专用扩展。

源码约数十 MB，原模型约 5.04 GB；预打包数组、JIT 缓存及服务诊断文件在运行时生成。需为 `/dev/shm` 留出数 GB 空间，主机内存建议沿用比赛分配，不将 GPU 显存与主机内存混淆。

## 3. 模型、数据及运行资源

使用主办方原始 `/workspace/MiniCPM5-2B`。safetensors 文件为 `model-00000-of-00001.safetensors`，5033557096 bytes，SHA256：

```text
14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c
```

模型配置、tokenizer、chat template 的逐文件哈希随源码提供。新容器应先按主办方方式准备相同 checkpoint，不能换同名模型。

Math 数据沿用比赛容器的 `/workspace/evalscope-datasets/math_500`。如迁移环境，将原目录完整复制到该位置，或使用 EvalScope 提供的 `AI-ModelScope/MATH-500` 数据源准备相同文件，再用检查工具核对 SHA256：`test.jsonl` 为 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`，446564 bytes，包含 500 题；官方 Level 3 子集为全部 105 题。性能脚本自行生成 random 请求，无额外数据集。

新容器下载数据集可使用镜像自带 CLI（该版本使用 `--repo-type dataset`）：

```bash
modelscope download AI-ModelScope/MATH-500 --repo-type dataset \
  --local-dir /workspace/evalscope-datasets/math_500
```

下载后必须通过下方哈希检查，不能混入其他修订的数据。

### 启动前必做：从原模型生成预打包数组

**此步骤是启动服务的必要前提，不能省略。** 在天数容器内、启动 `vllm serve` 之前执行以下命令。环境检查与权重生成均须成功退出后，才能继续安装和启动；生成脚本会核对全部 45 个文件的 SHA256，末尾输出 `"complete": true`。

```bash
cd /workspace/tianshu-pack/vllm-plugin-FL
python3 tools/check_tianshu_environment.py --model /workspace/MiniCPM5-2B \
  --dataset /workspace/evalscope-datasets/math_500
python3 tools/prepare_tianshu_weights.py --model /workspace/MiniCPM5-2B --output-root /
```

工具仅依赖 NumPy 1.26.4 与 Python 标准库，不使用 GPU，不读取评测题、激活、旧实验或已有结果。它从 BF16 原权重生成 42 层 Down 文件及 LM 的 `WD.npy`、`S4.npy`、`ZD.npy`，部署到 `/dev/shm/vllm-fl-tianshu-assets/weights/`。组大小 128，按原实现进行 BF16 scale 舍入、4bit 打包，逐文件和逐数组核对固定 SHA256；已有文件一致则复用，不一致会报错。

提交包只带生成代码和格式/哈希，不带数组。**容器重启或其他操作清空 `/dev/shm` 后，必须重新执行上述权重生成命令，再启动服务。** 如果 45 个文件仍然完整且 SHA256 一致，可以直接复用，不需要每次重启 vLLM 都重新生成。权重生成是部署准备步骤，不进入服务就绪后的请求处理流程。

权重缓冲与内核编译缓存的准备方式不同：**预打包权重需要手动执行本节脚本；内核编译缓存由服务自动重建。** 生成命令报错或未成功完成时，应先解决准备问题，再执行第 5 节启动命令。

## 4. 安装

ZIP 根目录直接包含上述四项，不额外套一层目录；解压时将目标目录指定为 `/workspace/tianshu-pack`。两个仓库保持同级，无须替换原有 `/workspace/vllm-plugin-FL`。在包根目录执行：

```bash
cd /workspace/tianshu-pack
sha256sum --check --status vllm-plugin-FL/SHA256SUMS
cd vllm-plugin-FL
VLLM_VENDOR= SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_PLUGIN_FL=20261102 \
  python3 -m pip install --no-index --no-deps --no-build-isolation .
export VLLM_FL_TIANSHU_SOURCE_ROOT=/workspace/tianshu-pack/vllm-plugin-FL
export VLLM_FL_TIANSHU_GEMS_SOURCE_ROOT=/workspace/tianshu-pack/FlagGems
python3 -m pytest --noconftest tests/test_tianshu_defaults.py -q
```

安装时固定的版本号 `20261102` 是交付版本标记；真实源码提交号见 `vllm-plugin-FL/SOURCE_COMMITS.json`，完整性以源码哈希为准。

默认加载器把同级 FlagGems 的 `src` 加入服务 Python 路径，故不需覆盖系统厂商算子包。缺失或修改运行源码、模型权重格式、厂商 ABI 时会拒绝启动；复现者不应重新生成源码清单来绕过不一致。

## 5. 启动

**先确认已完成第 3 节“启动前必做”的权重生成，且 `/dev/shm/vllm-fl-tianshu-assets/weights/` 中的文件仍然存在。下面的启动脚本不会补做权重生成；缺少缓冲文件时，必须先返回第 3 节重新生成。**

在干净终端执行，不 source 旧 `model.env.sh`，也不带入其他实验变量：

```bash
cd /workspace/tianshu-pack/vllm-plugin-FL
bash tools/serve_tianshu.sh
```

脚本自动选择本包源码和同级 FlagGems，检查 GPU 空闲及 9031 端口可用，并遵守本环境既定北京时间 06:00—23:58 的运行窗口。实际命令保持为：

```bash
/usr/local/bin/vllm serve /workspace/MiniCPM5-2B \
  --port 9031 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --served-model-name minicpm \
  --gpu-memory-utilization 0.85 \
  --max-model-len 131072
```

这三个显式配置同样必须实际生效。默认入口仍加载 94 项已采用实现设置与 42 个导入钩子；不改模型、请求、采样参数或显式服务配置。

**空缓存启动耗时较长属于正常初始化现象。** 本包不携带内核编译缓存。首次部署，或相关缓存被清空、失效后，服务会自动进行内核 JIT 编译、预热与图捕获；就绪等待可能达到数分钟或更长，实际耗时取决于编译资源及缓存状态。日志显示这些初始化步骤且进程仍正常运行时，请耐心等待，不要仅因短时间尚未响应就反复重启。

**以健康检查成功作为就绪判据。** 使用下方 `/health` 和 `/v1/models` 检查，确认服务就绪后再执行正式评测；就绪前连接暂时失败可能是初始化尚未完成。若出现明确报错或进程退出，应按日志排查，不能一概视为正常等待。空缓存启动准备耗时与服务就绪后的请求 TTFT、吞吐分别记录，评测仍遵循官方脚本。

在另一终端检查：

```bash
curl --fail http://127.0.0.1:9031/health
curl --fail http://127.0.0.1:9031/v1/models
```

默认加载记录在 `/dev/shm/vllm-fl-tianshu-r14-*/framework_defaults/bootstrap_*.json`；检查 `enabled=true`、源码位置和 `configured_profile_variables=94`。服务日志应显示 `FULL_DECODE_ONLY`、显存比例 0.85、max model len 131072。编译缓存生成在 `/dev/shm/vllm-fl-tianshu-kernel-cache`。

## 6. 正式评测

同一服务上依次执行精度和吞吐测试，完整保留新生成的日志与结果。以下目录由本次执行创建，不是随包历史记录。

```bash
mkdir -p /workspace/tianshu-reproduction
export VLLM_PLUGINS=fl
evalscope eval \
  --model minicpm \
  --api-url http://127.0.0.1:9031/v1/chat/completions \
  --api-key EMPTY --eval-type openai_api --datasets math_500 \
  --dataset-args '{"math_500":{"dataset_id":"/workspace/evalscope-datasets/math_500","subset_list":["Level 3"]}}' \
  --eval-batch-size 8 --timeout 3600 \
  --generation-config '{"temperature":1.0,"top_p":0.95,"max_tokens":32768}' \
  --work-dir /workspace/tianshu-reproduction/math --ignore-errors

mkdir -p /workspace/tianshu-reproduction/perf
cd /workspace/tianshu-reproduction/perf
python3 /workspace/tianshu-pack/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
  --model /workspace/MiniCPM5-2B --served-model-name minicpm --port 9031 \
  --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'
```

| 场景 | 输入 / 输出长度 | 并发 | 每轮请求 | 轮数 |
|---|---|---:|---:|---:|
| 4K | 4096 / 1024 | 64 | 256 | 4 |
| 16K | 16384 / 1024 | 64 | 128 | 4 |

保持官方脚本及全部八轮 1536 个请求。脚本按原逻辑排除首轮，汇总后三轮，指标使用 total tok/s。不能把小规模诊断当成正式成绩。

Math 报告、predictions、reviews 必须各自保留 Level 3 全部 105 题；正确数除以 105，失败和截断题不能删除。检查 benchmark 原始 CSV 每档四轮完整、各轮成功请求数及 token 总数；任何失败均不能通过删行获得通过结果。正确率要求 ≥95%，两档吞吐不低于官网对应原始 baseline 的 99%，Mean TTFT 不高于其 101%。

570 的既有参考值为 Math 101/105（96.19%）、4K 7037.33 total tok/s、16K 4996.17 total tok/s；Mean TTFT 分别 3015.93 和 101065.79 ms。这些为用户提供的既有读数，不是本次整理后的新成绩，也不等于官网原始 baseline。本次目录重构的启动/冒烟验证不能替代上述完整复测。

结束后 Ctrl-C 停止服务，使用 `ixsmi` 核对自己的 GPU 进程已退出。


## 7. 源码阅读入口

| 功能 | 文件或目录 |
|---|---|
| 平台入口、默认加载和源码检查 | `vllm_fl/__init__.py`、`vllm_fl/tianshu/bootstrap.py`、`resources.py` |
| 已采用的 94 项实现设置 | `vllm_fl/tianshu/r14_defaults.json` |
| 导入钩子的顺序和哈希 | `tests/fixtures/tianshu_r14_hook_chain.json` |
| Prefill 及 shape 派发 | `vllm_fl/tianshu/runtime/prefill_Qbase2_reciprocal_model/`、`m_range_prefill_service_v2/` 及各 `*_config/` |
| Decode 图内核适配 | `runtime/attention_combo_model_v2/`、`K_dual_decode_model/`、`first_anchor_model_v2/` |
| 执行代码与 ABI 校验 | `vllm_fl/tianshu/kernel_validation.py`、`kernel_fingerprints.json` |
| 独立的预打包生成工具 | `tools/prepare_tianshu_weights.py`、`vllm_fl/tianshu/quantization/buffers.json` |
| FlagGems 两处算子补丁 | `FlagGems/src/flag_gems/ops/flash_api.py`、`flash_kernel.py` |

`runtime` 下的 JSON 是当前运行需要的派发参数、权重格式或编译指纹；不包含历史吞吐/正确率结果。运行时产生的诊断记录放在 `/dev/shm`，不需要预先提供。本包保留官方仓库原有的测试和文档，个人实验目录不随包提交。


## 8. 技术报告与本次完整复现结果

包根目录 **report.pdf** 为 19 页技术报告，包含方案设计、算法公式、实现架构、
优化策略、环境、八轮原始结果、效果分析和源码阅读索引。

2026-11-03 使用包内最终计算源码，在独立 verify 分支按本文完整复现：

| 项目 | 本次结果 |
|---|---:|
| Math-500 Level 3 | 101/105，96.19% |
| 4K total tokens/s | 7043.65 |
| 4K Mean TTFT | 3053.93 ms |
| 16K total tokens/s | 5000.62 |
| 16K Mean TTFT | 101054.71 ms |
| 正式性能请求成功数 | 1536/1536 |

两档均保留四轮，按官方脚本取后三轮平均；全部 105 题均纳入正确率分母。
本次已从空目录重新生成全部 45 个权重文件，并重新建立 JIT 缓存。
新增技术报告与本节说明未改动已测的计算源码。启动前生成权重资源的必要步骤仍以第 3 节为准。

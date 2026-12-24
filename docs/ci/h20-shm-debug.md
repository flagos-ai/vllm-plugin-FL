# H20 `/dev/shm` 临时维护与验证方案

> 临时措施：用于定位和验证 H20 nightly 的 `No space left on device` / `/dev/shm` 耗尽问题。runner 侧根因修复后，应删除 `.github/workflows/h20-shm-debug.yml`、`.github/scripts/nvidia/h20_shm_debug.sh`，并移除 `.github/scripts/nvidia/setup.sh` 中的临时重挂逻辑。建议最晚于 2027-01-15 前移除。

## 背景

最近 3 次 vLLM nightly（#60、#61、#62）中，`h20-03` 与 `h20-47` 共 9 个 E2E job 失败，错误包括：

```text
OSError: [Errno 28] No space left on device
Error while creating shared memory segment /dev/shm/nccl-...: No space left on device
```

历史信息表明，DSW 托管的 H20 容器可能实际只获得约 64MB `/dev/shm`，即使 `docker create` 中带有 `--ipc=host` 或 `--shm-size`。Python `multiprocessing.Lock()` 会在 `/dev/shm` 创建信号量，tmpfs 按 4KB/文件计费；16 个 xdist worker 和 FlagGems 的大量锁可能迅速耗尽。

也可能节点已经是大容量 `/dev/shm`，因残留共享段写满。因此方案必须先取证，再按情况处理。

## 临时修复架构

方案分为两部分：

1. **诊断/验证 workflow**：每天北京时间 01:00 运行，记录基线；节点忙则跳过；容器内低可用空间时重挂 32GiB tmpfs；执行压力测试和真实 E2E。
2. **NVIDIA `setup.sh` 条件重挂**：所有 H20 CI job 在自己的容器内检查 `/dev/shm`，可用空间低于 1GiB 时重挂 32GiB tmpfs。

关键点：`--ipc=host` 只共享 IPC namespace，不共享 mount namespace。容器内重挂只影响当前 job 容器，不会修改宿主机挂载；因此必须把同样的重挂逻辑放进 nightly 的 `setup.sh`，才能修复后续 nightly，而不能依赖前一个 debug job。

## 调度

- 定时：每天北京时间 01:00（UTC 17:00），在 nightly 前运行。
- 手动：GitHub Actions → `H20 /dev/shm Debug` → Run workflow。
- Runner：`[self-hosted, Linux, X64, flagcicd-h20]`
- 容器：与 main 分支 NVIDIA CI 一致的 `v0.24.0-cuda-ci` 镜像和参数。
- 超时：60 分钟。
- 串行化：对 `/data` 目录加 `flock` + GitHub concurrency group。锁不放在 `/dev/shm`，重挂后仍然有效。

## 模式

### `diagnose`

只记录基线，不修改任何资源：

```bash
df -h /dev/shm
find /dev/shm -maxdepth 1 -type f | wc -l
du -xsh /dev/shm
lsof +D /dev/shm
ipcs -m
```

### `maintain`

1. 对 `/data` 目录加 `flock`，避免多个维护 run 并发；
2. 若 `nvidia-smi` 显示节点已有 GPU 进程，直接跳过；
3. 若 `/dev/shm` 可用空间低于 1GiB，在当前 job 容器内重挂 32GiB tmpfs；
4. 运行 16 worker × 1000 个 `multiprocessing.Lock()` 压力测试；
5. 输出处理前后对照。

### `verify`

在 `maintain` 基础上继续执行真实回归：

```bash
python3 tests/run.py \
  --platform nvidia \
  --device h20 \
  --scope e2e \
  --stage nightly \
  --task inference \
  --cases '[{"model":"qwen3_6","case":"35b_a3b_tp2_eager"}]' \
  --output-dir test-results/h20-shm-debug
```

## 安全边界

- 不执行 `docker system prune -a`。
- 不批量删除容器。
- 不按文件年龄删除 `sem.*` / `psm.*`；年龄不代表空闲。
- 不自动删除 SysV 共享段。
- 不使用 `lsof` 结果作为跨容器删除依据；容器 PID namespace 通常看不到其他容器进程。
- 压力测试使用 `fork` context，CPython 会对这类 `multiprocessing.Lock()` 立即 `sem_unlink`，对象随最后一个 FD 关闭释放；测试结束后关闭 Queue 并 join 子进程。
- 维护任务安排在 nightly 前，检测到 GPU 进程时跳过。
- 容器内重挂是私有 mount namespace 操作，不修改宿主机挂载。

## 判定标准

| 观察 | 结论 |
|---|---|
| 初始约 63MB，重挂 32GiB 后压力测试和 E2E 均通过 | 确认 DSW 容器 `/dev/shm` 限制 |
| 初始为大容量但写满，当前容器重挂后 E2E 通过 | 确认当前容器视图可恢复；宿主机残留需单独排查 |
| 压力测试通过但真实 E2E 仍失败 | `/dev/shm` 不是唯一根因 |
| 当日通过、次日再次失败 | 需要 runner 侧自动清理/扩容或修复泄漏源 |

## 输出

- GitHub Actions 日志：完整基线、处理动作、压力测试和 E2E 结果。
- Artifact：`h20-shm-debug-<runner>-<run_id>-<attempt>`，保留 14 天。
- 临时修复报告：`/Users/egonsun/ci-monitor/h20-shm-temporary-fix-report.md`。

## 回滚

1. 在 GitHub Actions 中取消正在运行的 debug job。
2. 在默认分支删除临时 workflow 和脚本：
   ```bash
   git rm .github/workflows/h20-shm-debug.yml
   git rm .github/scripts/nvidia/h20_shm_debug.sh
   ```
3. 移除 `.github/scripts/nvidia/setup.sh` 中以 `TEMPORARY:` 开头的重挂逻辑。
4. 删除或废弃本文档。
5. 合入默认分支后，定时任务才会停止。

# HY4 Final in the C550 base container

Use the public base image pinned by digest in the adjacent Dockerfile.
On each of two hosts reserve eight idle C550 devices, use host networking,
32 GiB of shared memory, unlimited memlock and expose /dev/mxcd, /dev/dri
and /dev/infiniband. Mount the authorized W8A8 checkpoint read-only at /model.
Use a trusted network. Rank 0 serves on all interfaces on port 8058.

Enter Bash in each fresh base container, get the same plugin revision and
run these commands at the repository root. The installer checks and builds
the pinned FlagCX sources, selects the matching FlagGems-vllm revision and
installs the plugin. No Docker socket or additional Python wheels are needed.
For offline installation pass the absolute directory from sources.sh fetch
after --all.

    bash examples/hy4_c550/install.sh --all

Export NODE_RANK (0 or 1), NODE_IP, MASTER_ADDR (the rank 0 address),
SOCKET_IFNAME and ROCE_HCA (comma-separated). Set GID_INDEX if needed.
Check the command on both stages before starting.

    bash examples/hy4_c550/launch.sh --dry-run

Start rank 1 first and rank 0 immediately afterwards. For startup only use
the command below on both hosts. It waits for HTTP 200 from rank 0 and
stops only its own process group without sending inference requests.

    bash examples/hy4_c550/launch.sh --check

For a persistent service omit --check on both hosts.

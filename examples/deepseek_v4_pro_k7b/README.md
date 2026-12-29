# Run inside the public C550 base image

Use four fresh containers, one per host, based on the COMPILER_IMAGE digest
in Dockerfile.public. Use the host network and IPC, unlimited memlock, access
to /dev/dri, /dev/mxcd and /dev/infiniband, and the same optional verbs
provider mounts as serve.sh. Mount the licensed checkpoint read-only at
/model and a writable per-host results directory at /output. No Docker
daemon is used inside a container.

Get the same source revision in each container. From the checkout root run:

    K7B_PYPI=tuna bash examples/deepseek_v4_pro_k7b/install.sh

This replaces the container's vLLM and operator stack, installs this plugin
and runs a short-profile prepare-only check. For offline installation pass
--offline /packages using the verified directory from install_public.py
--download-only. Never run the installer on the host.

Export NODE_RANK (0 through 3), NODE_IP, MASTER_ADDR (the address of stage
0), IFACE, ROCE_HCA (comma-separated) and, if needed, GID_INDEX (default 3).
Each node must have eight idle C550 devices. Choose the same PROFILE on all
hosts and provide a fresh RUN_DIR when repeating the run.

    export PROFILE=short RUN_DIR=/output/short
    bash examples/deepseek_v4_pro_k7b/launch.sh --dry-run
    bash examples/deepseek_v4_pro_k7b/launch.sh

Start stage 0 and then the remaining stages without waiting for readiness.
The endpoint is http://127.0.0.1:8000/health on stage 0. The dry run only
prints parameters. No queries or performance tests are issued automatically.

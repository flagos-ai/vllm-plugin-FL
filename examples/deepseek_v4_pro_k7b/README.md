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

The MetaX repository replaced the `apache-tvm-ffi` 0.1.11+maca wheel at the
same URL. Online installation accepts only the build whose SHA-256 starts
with `66be74e7`. Offline validation also accepts the previous exact build
(`6c727059`) for existing benchmark kits. Each install prints the full
digest of every artifact. Use one verified package set for all four stages.
Compare the 24 digests, since the version string alone cannot distinguish
these builds. Other file changes still fail the check.

Export NODE_RANK (0 through 3), NODE_IP, MASTER_ADDR (the address of stage
0), IFACE, ROCE_HCA (comma-separated) and, if needed, GID_INDEX (default 3).
Each node must have eight idle C550 devices. Choose the same PROFILE on all
hosts and provide a fresh RUN_DIR when repeating the run.

    export PROFILE=short RUN_DIR=/output/short
    bash examples/deepseek_v4_pro_k7b/launch.sh --dry-run
    bash examples/deepseek_v4_pro_k7b/launch.sh

Start stage 0 and then the remaining stages without waiting for readiness.
The endpoint is http://127.0.0.1:8000/health on stage 0. The dry run checks
the optional compiler selection and prints the launch command. It does not
start the service or send requests.

## Select the FlagTree compiler

The public base supplies FlagTree `317a0249`. To compare with the archived
compiler, use `Dockerfile.tree` to rebuild `3e4e3e1f` from pinned inputs.
Use the same compiler on all four stages. Stop the previous service before
switching, and choose a new results directory for each run.

### Build and launch the optional image on the host

From the same PR checkout on each host, build the public image first.
`build_tree.sh` checks its revision and creates a separate image tag. Set
`MODEL_DIR` to the absolute checkpoint directory on the host and export the
network and rank variables listed above.

    (
        set -eu
        DS=examples/deepseek_v4_pro_k7b
        K7B_IMAGE=fl-deepseek-v4-pro:k7b bash "$DS/build.sh" --public
        K7B_IMAGE=fl-deepseek-v4-pro:k7b K7B_TREE_IMAGE=fl-deepseek-v4-pro:k7b-tree \
            bash "$DS/build_tree.sh"
        K7B_IMAGE=fl-deepseek-v4-pro:k7b-tree PROFILE=short \
            RUN_DIR="$PWD/tree-short-pp$NODE_RANK" bash "$DS/serve.sh"
    )

The image already contains the plugin and the rebuilt compiler. To run
the default compiler with `serve.sh`, select `fl-deepseek-v4-pro:k7b`.

### Switch an installed public container to the rebuilt compiler

If you used `install.sh`, stop the service processes and keep the four
containers running. On each host, set `DS_OUTPUT` to the directory mounted
at `/output` in that container. From the matching PR checkout, build only
the compiler stage and copy its wheel into a fresh directory.

    (
        set -eu
        DS=examples/deepseek_v4_pro_k7b
        mkdir "${DS_OUTPUT:?}/tree-wheels"
        docker build --target compiler -f "$DS/Dockerfile.tree" \
            -t fl-deepseek-v4-pro:k7b-compiler .
        cid=$(docker create fl-deepseek-v4-pro:k7b-compiler true)
        trap 'docker rm "$cid" >/dev/null' EXIT
        docker cp "$cid:/opt/k7b-wheels/." "$DS_OUTPUT/tree-wheels/"
    )

In each running container, use the same rank and network variables and
run the following from the PR root.

    (
        set -eu
        test ! -e /opt/k7b-tree
        /opt/conda/bin/python -m pip install --no-index --no-deps \
            --target /opt/k7b-tree /output/tree-wheels/flagtree-*.whl
        export PROFILE=short RUN_DIR=/output/tree-short
        bash examples/deepseek_v4_pro_k7b/launch.sh --dry-run
        bash examples/deepseek_v4_pro_k7b/launch.sh
    )

When `/opt/k7b-tree` exists, `launch.sh` puts it first on `PYTHONPATH`
and rejects an unexpected FlagTree version or a Triton module outside
`/opt/k7b-tree/triton`. Confirm `Operator set: archive` and
`0.7.0+metax` in each startup log. To return to `Operator set: public`
(`0.7.0+metax.git317a0249`), repeat the public installation in a fresh
base container without that directory. A dry run alone does not confirm
worker initialization.

"""Run the vLLM CLI using the plugin from this test checkout."""

import sys
from pathlib import Path


def main() -> None:
    import vllm_fl

    checkout = Path(__file__).resolve().parents[3]
    source = Path(vllm_fl.__file__).resolve()
    print(f"vLLM-FL source: {source}", flush=True)
    if not source.is_relative_to(checkout):
        raise SystemExit(f"Expected vllm_fl under the test checkout {checkout}")

    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv[0] = "vllm"
    vllm_main()


if __name__ == "__main__":
    main()

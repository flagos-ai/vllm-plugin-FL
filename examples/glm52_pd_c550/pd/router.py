# SPDX-License-Identifier: Apache-2.0
# 1P1D disaggregated serving proxy for FlagcxConnector
#
# Usage:
#   python3 router.py \
#     --host 0.0.0.0 --port 8000 \
#     --prefill http://<prefill_host>:<vllm_port> <FLAGCX_BOOTSTRAP_PORT> [<other_prefill_node_ip> ...] \
#     --decode  http://<decode_host>:<vllm_port> \
#     [--admission {off,lookahead,cohort} --p-tokens N --d-tokens N --d-slots N]
#
# FLAGCX_BOOTSTRAP_PORT is the ZMQ side-channel BASE port (default 8998).

import argparse
import asyncio
import itertools
import os
import urllib.parse
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

global_args = None


async def wait_for_health(prefill_clients, decode_clients, ready):
    for client_info in prefill_clients:
        while True:
            try:
                response = await client_info["client"].get("/health")
                response.raise_for_status()
                break
            except Exception as exc:
                print(f"Waiting for prefill {client_info['url']}/health: {exc}")
                await asyncio.sleep(1)
        print(f"Prefill {client_info['url']} is healthy.")
    for client_info in decode_clients:
        while True:
            try:
                response = await client_info["client"].get("/health")
                response.raise_for_status()
                break
            except Exception as exc:
                print(f"Waiting for decode {client_info['url']}/health: {exc}")
                await asyncio.sleep(1)
        print(f"Decode {client_info['url']} is healthy.")
    if app.state.admission is not None:
        # Budget estimates use the engine's own context limit.
        response = await prefill_clients[0]["client"].get("/v1/models")
        response.raise_for_status()
        app.state.admission.max_model_len = response.json()["data"][0]["max_model_len"]
        print(f"Admission max_model_len={app.state.admission.max_model_len}")
    ready.set()
    print("All prefill and decode instances are ready.")


@asynccontextmanager
async def lifespan(app):
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    for url, side_channel_port, *other_hosts in global_args.prefill:
        parsed_url = urllib.parse.urlparse(url)
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None, max_keepalive_connections=None
                    ),
                ),
                "url": url,
                "remote_host": parsed_url.hostname,
                # Hosts of a multi-node Prefill, in node-rank order.
                "remote_hosts": [parsed_url.hostname, *other_hosts],
                "side_channel_port": side_channel_port,
            }
        )

    for url in global_args.decode:
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None, max_keepalive_connections=None
                    ),
                ),
                "url": url,
            }
        )

    app.state.admission = None
    if global_args.admission != "off":
        from pipeline_cohort import PipelineAdmission

        if len(app.state.prefill_clients) != 1 or len(app.state.decode_clients) != 1:
            raise ValueError("Capacity admission requires exactly one P and one D")
        app.state.admission = PipelineAdmission(
            global_args.admission,
            prefill_tokens=global_args.p_tokens,
            decode_tokens=global_args.d_tokens,
            decode_slots=global_args.d_slots,
        )
    asyncio.create_task(
        wait_for_health(
            app.state.prefill_clients, app.state.decode_clients, app.state.ready
        )
    )
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))
    print(
        f"Got {len(app.state.prefill_clients)} prefill clients and {len(app.state.decode_clients)} decode clients."
    )

    yield

    if app.state.admission is not None:
        await asyncio.gather(*app.state.admission.jobs, return_exceptions=True)
    for c in app.state.prefill_clients:
        await c["client"].aclose()
    for c in app.state.decode_clients:
        await c["client"].aclose()


app = FastAPI(lifespan=lifespan)


async def send_to_prefill(prefill_client, endpoint, req_data, request_id):
    data = req_data.copy()
    data["kv_transfer_params"] = {"do_remote_decode": True, "do_remote_prefill": False}
    data["stream"] = False
    data["max_tokens"] = 1
    if "max_completion_tokens" in data:
        data["max_completion_tokens"] = 1
    data.pop("stream_options", None)
    headers = {"X-Request-Id": request_id}
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = await prefill_client["client"].post(
            endpoint, json=data, headers=headers
        )
        if 400 <= response.status_code < 500:
            # A rejected input did not allocate a producer request. Preserve the
            # client error so bounded admission need not stop healthy backends.
            detail = response.text
            await response.aclose()
            raise HTTPException(status_code=response.status_code, detail=detail)
        response.raise_for_status()
        await response.aclose()
    except HTTPException:
        raise
    except Exception as exc:
        import traceback

        print(
            f"Prefill request {request_id} error: {type(exc).__name__}: {exc!r}",
            flush=True,
        )
        traceback.print_exc()
        raise HTTPException(status_code=502, detail="Prefill request failed") from exc


async def stream_from_decode(
    prefill_client, decode_client, endpoint, req_data, request_id
):
    data = req_data.copy()
    data["kv_transfer_params"] = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_host": prefill_client["remote_host"],
        "remote_port": prefill_client["side_channel_port"],
    }
    if len(prefill_client["remote_hosts"]) > 1:
        data["kv_transfer_params"]["remote_hosts"] = prefill_client["remote_hosts"]
    headers = {"X-Request-Id": request_id}
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with decode_client["client"].stream(
        "POST", endpoint, json=data, headers=headers
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


async def _handle_completions(api, request):
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")
    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())
        prefill_client = app.state.prefill_clients[next(app.state.prefill_iterator)]
        decode_client = app.state.decode_clients[next(app.state.decode_iterator)]
        if app.state.admission is not None:
            return await app.state.admission.handle(
                api,
                req_data,
                request_id,
                prefill_client,
                decode_client,
                send_to_prefill,
                stream_from_decode,
            )
        # FlagCX producer workers must commit reqs_need_send before Decode asks
        # for the same request. Launching both sides concurrently races on fast
        # Decode nodes and produces an external-cache false hit with no KV data.
        await send_to_prefill(prefill_client, api, req_data, request_id)

        async def generate():
            async for chunk in stream_from_decode(
                prefill_client, decode_client, api, req_data, request_id
            ):
                yield chunk

        media_type = (
            "text/event-stream" if req_data.get("stream") else "application/json"
        )
        return StreamingResponse(generate(), media_type=media_type)
    except Exception as e:
        import sys
        import traceback

        print(f"Error in proxy [{api}]: {e}")
        print("".join(traceback.format_exception(*sys.exc_info())))
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.get("/health")
async def health():
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Backends are not ready")
    for backend in app.state.prefill_clients + app.state.decode_clients:
        try:
            response = await backend["client"].get("/health", timeout=5)
            response.raise_for_status()
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Backend unavailable") from exc
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


def parse_args():
    parser = argparse.ArgumentParser(
        description="1P1D proxy for FlagcxConnector (ZMQ side-channel)"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument(
        "--prefill",
        nargs="+",
        action="append",
        dest="prefill_raw",
        metavar=("URL", "ZMQ_PORT"),
        help="Prefill URL, ZMQ side-channel base port (= FLAGCX_BOOTSTRAP_PORT, "
        "default 8998), then the IPs of the other Prefill nodes in node-rank "
        "order when Prefill spans several nodes",
    )
    parser.add_argument(
        "--decode",
        nargs=1,
        action="append",
        dest="decode_raw",
        metavar="URL",
        help="Decode vllm URL",
    )
    parser.add_argument(
        "--admission",
        choices=("off", "lookahead", "cohort"),
        default="off",
        help="Bounded 1P1D admission; off forwards transparently",
    )
    parser.add_argument(
        "--p-tokens",
        type=int,
        default=73728,
        help="Prefill KV tokens staged before handoff (admission only)",
    )
    parser.add_argument(
        "--d-tokens",
        type=int,
        default=131072,
        help="Decode KV tokens reserved as prompt+max output (admission only)",
    )
    parser.add_argument(
        "--d-slots",
        type=int,
        default=64,
        help="Decode concurrent requests, match --max-num-seqs (admission only)",
    )

    args = parser.parse_args()
    args.prefill = []
    for item in args.prefill_raw or []:
        url = item[0]
        port = int(item[1]) if len(item) >= 2 else 8998
        args.prefill.append((url, port, *item[2:]))
    args.decode = [item[0] for item in (args.decode_raw or [])]

    if not args.prefill:
        parser.error("At least one --prefill URL is required.")
    if not args.decode:
        parser.error("At least one --decode URL is required.")
    return args


if __name__ == "__main__":
    global_args = parse_args()
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)

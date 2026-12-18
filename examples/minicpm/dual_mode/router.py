import argparse
from collections.abc import AsyncIterator

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from multidict import CIMultiDict

session_key = web.AppKey("session", ClientSession)
routes_key = web.AppKey("backends", dict)
hop_headers = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def forwarded_headers(headers, excluded=()):
    connection_headers = {
        name.strip().lower()
        for value in headers.getall("Connection", ())
        for name in value.split(",")
    }
    skip = hop_headers | connection_headers | set(excluded)
    return CIMultiDict(
        (key, value) for key, value in headers.items() if key.lower() not in skip
    )


async def upstream_session(app: web.Application) -> AsyncIterator[None]:
    timeout = ClientTimeout(total=None, connect=10, sock_read=600)
    async with ClientSession(timeout=timeout, auto_decompress=False) as client:
        app[session_key] = client
        yield


async def proxy(request: web.Request) -> web.StreamResponse:
    is_batch = request.path.startswith("/batch/")
    mode = "batch-827" if is_batch else "general"
    path = request.path.removeprefix("/batch") if is_batch else request.path
    client = request.app[session_key]
    backend = request.app[routes_key][mode]
    response = None

    try:
        async with client.request(
            request.method,
            backend + path,
            params=request.query,
            headers=forwarded_headers(
                request.headers, {"host", "content-length", "expect"}
            ),
            data=await request.read() if request.can_read_body else None,
            allow_redirects=False,
        ) as upstream:
            headers = forwarded_headers(upstream.headers)
            headers["X-MiniCPM-Mode"] = mode
            response = web.StreamResponse(status=upstream.status, headers=headers)
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response
    except (ClientError, OSError, TimeoutError) as error:
        if response is not None and response.prepared:
            if request.transport is not None:
                request.transport.close()
            return response
        status = 504 if isinstance(error, TimeoutError) else 502
        return web.json_response(
            {
                "error": {
                    "message": f"{mode} backend request failed",
                    "type": "upstream_error",
                }
            },
            status=status,
            headers={"X-MiniCPM-Mode": mode},
        )


def main():
    parser = argparse.ArgumentParser(
        description="Route ordinary MiniCPM5 traffic and opt-in #827 batch traffic."
    )
    parser.add_argument("--port", type=int, default=9160)
    parser.add_argument("--general", default="http://127.0.0.1:9161")
    parser.add_argument("--batch", default="http://127.0.0.1:9162")
    args = parser.parse_args()
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app[routes_key] = {
        "general": args.general.rstrip("/"),
        "batch-827": args.batch.rstrip("/"),
    }
    app.cleanup_ctx.append(upstream_session)
    for prefix in ("", "/batch"):
        for path in ("/health", "/v1/models"):
            app.router.add_get(prefix + path, proxy)
        for path in ("/v1/completions", "/v1/chat/completions"):
            app.router.add_post(prefix + path, proxy)
    web.run_app(
        app,
        host="127.0.0.1",
        port=args.port,
        access_log=None,
        handler_cancellation=True,
    )


if __name__ == "__main__":
    main()

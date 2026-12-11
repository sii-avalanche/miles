import asyncio
from collections import OrderedDict
import json
import logging
import sys
import time

import httpx
import setproctitle
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

from miles.router.config import MilesRouterConfig
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.workers.argv_utils import parse_config_argv

logger = logging.getLogger(__name__)


def run_router(config: MilesRouterConfig):
    """
    Run the Miles router with the specified configuration.
    """
    # Spawned as a fresh interpreter, so it inherits no logging config.
    configure_logger_raw("miles_router")
    # Visible to `pkill -9 miles`; without this the daemon inherits "python".
    setproctitle.setproctitle("miles-router")

    # Initialize the router with tokenizer and lazy worker initialization
    miles_router = MilesRouter(config, verbose=False)

    # Start the server
    uvicorn.run(miles_router.app, host=config.host, port=config.port, log_level="info")


class MilesRouter:
    def __init__(self, config: MilesRouterConfig, verbose=False):
        """Initialize the miles-router with SGLang router address"""
        self.config = config
        self.verbose = verbose

        self.app = FastAPI()
        self.app.router.on_startup.append(self._start_background_health_check)

        # URL -> Active Request Count (load state)
        self.worker_request_counts: dict[str, int] = {}
        # URL -> Consecutive Failures
        self.worker_failure_counts: dict[str, int] = {}
        # Quarantined workers excluded from routing pool
        self.dead_workers: set[str] = set()
        # Sticky routing table: X-SMG-Routing-Key -> (worker URL, last_seen_monotonic)
        self.routing_table: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self.max_routing_entries: int = 100_000
        # Idle TTL for sticky entries so finished trajectories stop inflating worker_pinned_counts
        self.session_ttl_secs: float = 600.0
        # URL -> number of live (non-expired) sticky routing keys currently pinned to this worker
        self.worker_pinned_counts: dict[str, int] = {}
        self._rr_cursor: int = 0
        self.total_requests: int = 0
        self.requests_with_routing_key: int = 0
        self.new_session_binds: int = 0
        self.same_worker_hits: int = 0
        self.rebind_count: int = 0

        self.client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=config.max_connections,
                max_keepalive_connections=min(config.max_connections, 512),
                keepalive_expiry=3.0,
            ),
            timeout=httpx.Timeout(config.timeout),
        )

        self._setup_routes()

    def _setup_routes(self):
        """Setup all the HTTP routes except catch-all proxy"""
        # sglang-router api
        self.app.post("/add_worker")(self.add_worker)
        self.app.post("/remove_worker")(self.remove_worker)
        self.app.get("/list_workers")(self.list_workers)
        self.app.get("/router_stats")(self.router_stats)
        # Catch-all route for proxying to SGLang - must be registered LAST
        self.app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])(self.proxy)

    async def _start_background_health_check(self):
        asyncio.create_task(self._health_check_loop())

    async def _check_worker_health(self, url):
        """Encapsulated health check logic for better maintainability."""
        try:
            response = await self.client.get(f"{url}/health", timeout=5.0)
            if response.status_code == 200:
                return url, True
            logger.debug(f"[miles-router] Worker {url} is unhealthy (Status: {response.status_code})")
        except Exception as e:
            logger.debug(f"[miles-router] Worker {url} health check failed: {e}")
        return url, False

    async def _health_check_loop(self):
        """Background loop to monitor worker health and adjust routing pool."""
        interval = self.config.health_check_interval
        threshold = self.config.health_check_failure_threshold

        while True:
            try:
                await asyncio.sleep(interval)

                urls = [u for u in self.worker_request_counts if u not in self.dead_workers]
                if not urls:
                    continue

                results = await asyncio.gather(*(self._check_worker_health(url) for url in urls))

                for url, is_healthy in results:
                    if url not in self.worker_request_counts:
                        continue
                    if not is_healthy:
                        failures = self.worker_failure_counts.get(url, 0) + 1
                        self.worker_failure_counts[url] = failures

                        if failures >= threshold:
                            logger.warning(
                                f"[miles-router] Worker {url} failed {threshold} consecutive health checks. Marking as DEAD."
                            )
                            self.dead_workers.add(url)
                            # TODO (chenyang): Connect back 'dead' workers requires a mechanism to sync
                            # model versions to avoid off-policy issues from stale weights, since these
                            # dead workers' parameters may not be refitted.
                    else:
                        self.worker_failure_counts[url] = 0

                logger.debug(
                    f"[miles-router] Health check complete. {len(self.worker_request_counts) - len(self.dead_workers)} workers healthy."
                )

            except asyncio.CancelledError:
                logger.warning("[miles-router] Background health check loop is being cancelled.")
                raise
            except Exception as e:
                logger.error(f"[miles-router] Unexpected error in health check loop: {e}", exc_info=True)
                await asyncio.sleep(5)

    async def proxy(self, request: Request, path: str):
        """Proxy all other requests to the SGLang router"""
        result = await self.do_proxy(request, path)
        return self.build_proxy_response(result)

    async def do_proxy(
        self,
        request: Request,
        path: str,
        body: bytes | None = None,
        headers: dict | None = None,
    ) -> dict:
        """Core proxy logic. Returns dict with request_body, response_body, status_code, headers."""
        if body is None:
            body = await request.body()
        if headers is None:
            headers = dict(request.headers)
        routing_key = self._extract_routing_key(headers)
        worker_url = self._use_url(routing_key=routing_key)
        url = f"{worker_url}/{path}"

        if body is not None:
            headers = {k: v for k, v in headers.items() if k.lower() not in ("content-length", "transfer-encoding")}

        is_idempotent = request.method.upper() in ("GET", "HEAD", "OPTIONS")
        retryable_errors: tuple[type[Exception], ...] = (
            (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.PoolTimeout,
                httpx.ReadError,
                httpx.RemoteProtocolError,
                httpx.WriteError,
            )
            if is_idempotent
            else (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.PoolTimeout,
            )
        )
        transport_errors = (httpx.TransportError, httpx.RemoteProtocolError)
        max_attempts = 3
        last_exc: Exception | None = None
        try:
            for attempt in range(1, max_attempts + 1):
                try:
                    response = await self.client.request(request.method, url, content=body, headers=headers)
                    content = await response.aread()
                    return {
                        "request_body": body,
                        "response_body": content,
                        "status_code": response.status_code,
                        "headers": dict(response.headers),
                    }
                except transport_errors as exc:
                    last_exc = exc
                    can_retry = isinstance(exc, retryable_errors) and attempt < max_attempts
                    logger.warning(
                        f"[miles-router] Upstream {type(exc).__name__} on {request.method} {url} "
                        f"(attempt {attempt}/{max_attempts}, retry={can_retry}): {exc}"
                    )
                    if not isinstance(exc, retryable_errors):
                        break
                    if attempt < max_attempts:
                        await asyncio.sleep(0.2 * attempt)
            return {
                "request_body": body,
                "response_body": json.dumps(
                    {"error": f"Upstream transport error: {type(last_exc).__name__}: {last_exc}"}
                ).encode(),
                "status_code": 502,
                "headers": {"content-type": "application/json"},
            }
        finally:
            self._finish_url(worker_url)

    def build_proxy_response(self, result: dict) -> Response:
        """Build HTTP response from proxy result with zero-copy raw bytes passthrough."""
        content = result["response_body"]
        status_code = result["status_code"]
        headers = result["headers"]
        headers = {
            k: v
            for k, v in headers.items()
            if k.lower() not in ("content-length", "transfer-encoding", "server", "date")
        }
        content_type = headers.get("content-type", "")
        return Response(content=content, status_code=status_code, headers=headers, media_type=content_type or None)

    async def add_worker(self, request: Request):
        """Add a new worker to the router.
        Supports providing the URL via query string or JSON body.
        Examples:
        - POST /add_worker?url=http://127.0.0.1:10090
        - POST /add_worker  with body {"url": "http://127.0.0.1:10090"}
        """
        worker_url = await self._parse_worker_url(request)
        if not worker_url:
            return JSONResponse(
                status_code=400, content={"error": "worker_url is required (use query ?url=... or JSON body)"}
            )

        # Add if new, keep a simple request count per worker
        if worker_url not in self.worker_request_counts:
            self.worker_request_counts[worker_url] = 0
            self.worker_failure_counts[worker_url] = 0
            # Initialize to current minimum pinned count so a late-joining/recovered worker doesn't absorb a burst
            self.worker_pinned_counts[worker_url] = min(self.worker_pinned_counts.values(), default=0)
            self.dead_workers.discard(worker_url)
            if self.verbose:
                print(f"[miles-router] Added new worker: {worker_url}")

        return {"status": "success", "worker_urls": self.worker_request_counts}

    async def remove_worker(self, request: Request):
        """Remove a worker from the router, using the same URL conventions as add_worker."""
        worker_url = await self._parse_worker_url(request)
        if worker_url is None:
            return JSONResponse(
                status_code=400, content={"error": "worker_url is required (use query ?url=... or JSON body)"}
            )

        self.worker_request_counts.pop(worker_url, None)
        self.worker_failure_counts.pop(worker_url, None)
        self.worker_pinned_counts.pop(worker_url, None)
        self.dead_workers.discard(worker_url)
        logger.info(f"[miles-router] Removed worker: {worker_url}")

        return {"status": "success", "worker_urls": self.worker_request_counts}

    async def _parse_worker_url(self, request: Request) -> str | None:
        if worker_url := request.query_params.get("url") or request.query_params.get("worker_url"):
            return worker_url

        body = await request.body()
        payload = json.loads(body) if body else {}
        return payload.get("url") or payload.get("worker_url")

    async def list_workers(self, request: Request):
        """List all registered workers"""
        return {"urls": list(self.worker_request_counts.keys())}

    async def router_stats(self, request: Request):
        """Return sticky-routing and worker health statistics for RL monitoring."""
        self._evict_expired_sessions(time.monotonic())
        subsequent = self.same_worker_hits + self.rebind_count
        if subsequent > 0:
            same_worker_rate: float | None = self.same_worker_hits / subsequent
        elif self.new_session_binds > 0:
            same_worker_rate = 1.0
        else:
            same_worker_rate = None
        return {
            "total_requests": self.total_requests,
            "requests_with_routing_key": self.requests_with_routing_key,
            "new_session_binds": self.new_session_binds,
            "subsequent_turn_requests": subsequent,
            "same_worker_hits": self.same_worker_hits,
            "rebind_count": self.rebind_count,
            "same_worker_rate": same_worker_rate,
            "active_sessions": len(self.routing_table),
            "healthy_workers": max(0, len(self.worker_request_counts) - len(self.dead_workers)),
            "total_workers": len(self.worker_request_counts),
            "dead_workers": len(self.dead_workers),
            "in_flight_requests": sum(self.worker_request_counts.values()),
        }

    @staticmethod
    def _extract_routing_key(headers: dict[str, str] | None) -> str | None:
        if not headers:
            return None
        for k, v in headers.items():
            if k.lower() == "x-smg-routing-key" and v:
                return v.strip()
        return None

    def _evict_expired_sessions(self, now: float) -> None:
        """Pop idle sticky entries older than session_ttl_secs in O(1) amortized from OrderedDict head."""
        cutoff = now - self.session_ttl_secs
        while self.routing_table:
            _, (oldest_url, oldest_ts) = next(iter(self.routing_table.items()))
            if oldest_ts >= cutoff:
                break
            self.routing_table.popitem(last=False)
            if oldest_url in self.worker_pinned_counts:
                self.worker_pinned_counts[oldest_url] = max(0, self.worker_pinned_counts[oldest_url] - 1)

    def _use_url(self, routing_key: str | None = None):
        """Select worker URL with sticky X-SMG-Routing-Key affinity and live-load-first balanced assignment."""
        now = time.monotonic()
        self.total_requests += 1
        rebound = False
        if routing_key:
            self.requests_with_routing_key += 1
            entry = self.routing_table.get(routing_key)
            if entry is not None:
                cached_url, _ = entry
                if cached_url in self.worker_request_counts and cached_url not in self.dead_workers:
                    self.same_worker_hits += 1
                    self.routing_table[routing_key] = (cached_url, now)
                    self.routing_table.move_to_end(routing_key)
                    self.worker_request_counts[cached_url] += 1
                    return cached_url
                rebound = True
                self.rebind_count += 1
                self.routing_table.pop(routing_key, None)
                if cached_url in self.worker_pinned_counts:
                    self.worker_pinned_counts[cached_url] = max(0, self.worker_pinned_counts[cached_url] - 1)
            self._evict_expired_sessions(now)

        if not self.dead_workers:
            candidates = list(self.worker_request_counts.keys())
        else:
            candidates = [w for w in self.worker_request_counts if w not in self.dead_workers]
        if not candidates:
            raise RuntimeError("No healthy workers available in the pool")

        # Rotate candidate order so tie-breaking spreads uniformly across all workers instead of piling on worker 0
        start = self._rr_cursor % len(candidates)
        rotated = candidates[start:] + candidates[:start]
        self._rr_cursor = (start + 1) % len(candidates)

        if routing_key:
            if not rebound:
                self.new_session_binds += 1
            # Live-load first (current in-flight requests), then non-expired live sessions, then RR tie-break
            url = min(rotated, key=lambda w: (self.worker_request_counts[w], self.worker_pinned_counts.get(w, 0)))
            self.routing_table[routing_key] = (url, now)
            self.worker_pinned_counts[url] = self.worker_pinned_counts.get(url, 0) + 1
            while len(self.routing_table) > self.max_routing_entries:
                _, (evicted_url, _) = self.routing_table.popitem(last=False)
                if evicted_url in self.worker_pinned_counts:
                    self.worker_pinned_counts[evicted_url] = max(0, self.worker_pinned_counts[evicted_url] - 1)
        else:
            url = min(rotated, key=self.worker_request_counts.get)

        self.worker_request_counts[url] += 1
        return url

    def _finish_url(self, url: str) -> None:
        """Mark the request to the given URL as finished"""
        if (count := self.worker_request_counts.get(url)) is None or count == 0:
            logger.info(f"[miles-router] Request to {url} finished after the worker was deregistered; ignoring")
            return
        self.worker_request_counts[url] = count - 1


if __name__ == "__main__":
    run_router(parse_config_argv(MilesRouterConfig, sys.argv[1:]))

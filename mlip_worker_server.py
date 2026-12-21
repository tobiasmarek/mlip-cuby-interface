#!/usr/bin/env python3

"""Unified persistent MLIP worker with pluggable transport and backend."""

from __future__ import annotations

import abc
import argparse
import inspect
import json
import os
import resource
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import mlip_workers

def _backend_name(worker_class: type[mlip_workers.MLIPWorker]) -> str:
    """Derive a backend name from a concrete worker class name."""
    class_name = worker_class.__name__
    suffix = "NetWorker" if class_name.endswith("NetWorker") else "Worker"
    return class_name.removesuffix(suffix).lower()


WORKER_CLASSES: dict[str, type[mlip_workers.MLIPWorker]] = {
    _backend_name(worker_class): worker_class
    for _, worker_class in inspect.getmembers(mlip_workers, inspect.isclass)
    if worker_class.__module__ == mlip_workers.__name__
    and issubclass(worker_class, mlip_workers.MLIPWorker)
    and not inspect.isabstract(worker_class)
}


class WorkerService:
    def __init__(self, worker: mlip_workers.MLIPWorker) -> None:
        self._worker = worker
        self._lock = threading.Lock()

    def handle(self, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        cmd = request.get("cmd")

        if cmd == "ping":
            return {"status": "ok", "result": "OK"}, False

        if cmd == "check_solvent_config":
            error = self._solvent_config_error(request)
            if error is not None:
                return {"status": "error", "error": error}, False
            return {"status": "ok", "result": "OK"}, False

        if cmd == "calculate":
            xyz = request.get("xyz")
            if not isinstance(xyz, str):
                return {"status": "error", "error": "Missing 'xyz' payload"}, False
            gradients = request.get("gradients", True)
            if not isinstance(gradients, bool):
                return {"status": "error", "error": "Invalid 'gradients' value"}, False
            charge = request.get("charge")
            if charge is not None:
                try:
                    charge = int(charge)
                except (TypeError, ValueError):
                    return {"status": "error", "error": "Invalid 'charge' value"}, False
            with self._lock:
                result = self._worker.calculate(xyz=xyz, gradients=gradients, charge=charge)
            return {"status": "ok", "result": result}, False

        if cmd == "shutdown":
            return {"status": "ok", "result": "bye"}, True

        return {"status": "error", "error": f"Unknown command: {cmd}"}, False

    def _solvent_config_error(self, request: dict[str, Any]) -> Optional[str]:
        backend, model, solvent = (request.get(key) for key in ("backend", "model", "solvent"))
        if not all(isinstance(value, str) for value in (backend, model, solvent)):
            return "Invalid worker configuration"
        worker_class = WORKER_CLASSES.get(backend)
        if worker_class is None:
            return f"Unknown backend: {backend}"
        try:
            solvent = worker_class.resolve_solvent(model, solvent)
        except ValueError as exc:
            return str(exc)
        if solvent is not None or self._worker.solvent is not None:
            if (worker_class, model, solvent) != (
                type(self._worker), self._worker.model_path, self._worker.solvent
            ):
                return "Conflicting model or solvent settings for the running worker"
        return None


class TransportServer(abc.ABC):
    def __init__(self, host: str, port: int, service: WorkerService) -> None:
        self.host = host
        self.port = port
        self.service = service

    @abc.abstractmethod
    def serve_forever(self) -> None:
        """Start serving requests until shutdown command is received."""


class HTTPTransportServer(TransportServer):
    def serve_forever(self) -> None:
        service = self.service

        class RequestHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                response = {"status": "error", "error": "Malformed request"}
                should_stop = False
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(length)
                    payload = json.loads(body.decode("utf-8"))
                    response, should_stop = service.handle(payload)
                except Exception as exc:
                    response = {"status": "error", "error": str(exc)}

                data = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

                if should_stop:
                    threading.Thread(target=self.server.shutdown, daemon=True).start()

            def log_message(self, format: str, *args: Any) -> None:
                return

        server = ThreadingHTTPServer((self.host, self.port), RequestHandler)
        server.serve_forever()


class ZeroMQTransportServer(TransportServer):
    def serve_forever(self) -> None:
        import zmq

        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(f"tcp://{self.host}:{self.port}")

        try:
            stop = False
            while not stop:
                payload = socket.recv_json()
                response, stop = self.service.handle(payload)
                socket.send_json(response)
        finally:
            socket.close(linger=0)
            context.term()


def build_transport(transport: str, host: str, port: int, service: WorkerService) -> TransportServer:
    transport_name = transport.lower()
    if transport_name == "http":
        return HTTPTransportServer(host=host, port=port, service=service)
    if transport_name == "zmq":
        return ZeroMQTransportServer(host=host, port=port, service=service)
    raise ValueError(f"Unsupported transport: {transport}")


def build_worker(
    backend: str,
    model_path: str,
    device: str,
    sp_only: bool,
    cpu_threads: int,
    cuda_memory_fraction: Optional[float],
    precision: str,
    solvent: Optional[str] = None,
) -> mlip_workers.MLIPWorker:
    backend_name = backend.lower()
    
    return WORKER_CLASSES[backend_name](
        model_path=model_path,
        device=device,
        sp_only=sp_only,
        cpu_threads=cpu_threads,
        cuda_memory_fraction=cuda_memory_fraction,
        precision=precision,
        solvent=solvent,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent MLIP worker server")
    parser.add_argument("--backend", required=True, choices=sorted(WORKER_CLASSES))
    parser.add_argument("--model", required=True, help="Path to model file")
    parser.add_argument("--transport", default="http", choices=["http", "zmq"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=["auto", "32", "64"])
    parser.add_argument("--solvent", help="Implicit solvent name")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--memory-limit-gb", type=float, default=0, help="Limit total memory usage to this many GB")
    parser.add_argument("--cuda-memory-fraction", type=float, default=None)
    parser.add_argument("--sp-only", action="store_true", help="Load model without gradients when supported")
    return parser.parse_args()


def apply_cpu_affinity(cpu_threads: int) -> None:
    if cpu_threads <= 0:
        return
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return

    allowed = sorted(os.sched_getaffinity(0))
    if not allowed:
        return

    keep = set(allowed[:min(cpu_threads, len(allowed))])
    os.sched_setaffinity(0, keep)


def apply_memory_limit_gb(limit_gb: float | None) -> None:
    if not limit_gb or limit_gb <= 0:
        return
    limit_bytes = int(limit_gb * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))


def validate_and_prepare(args: argparse.Namespace) -> None:
    if args.cpu_threads > 0:
        thread_count = str(args.cpu_threads)
        os.environ["OMP_NUM_THREADS"] = thread_count
        os.environ["MKL_NUM_THREADS"] = thread_count
        os.environ["OPENBLAS_NUM_THREADS"] = thread_count
        os.environ["VECLIB_MAXIMUM_THREADS"] = thread_count
        os.environ["NUMEXPR_NUM_THREADS"] = thread_count

    if args.cuda_memory_fraction is not None:
        if args.cuda_memory_fraction <= 0.0 or args.cuda_memory_fraction > 1.0:
            raise ValueError("--cuda-memory-fraction must be within (0, 1]")


def main() -> int:
    args = parse_args()
    apply_cpu_affinity(args.cpu_threads)
    apply_memory_limit_gb(args.memory_limit_gb)
    validate_and_prepare(args)

    worker = build_worker(
        backend=args.backend,
        model_path=args.model,
        device=args.device,
        sp_only=args.sp_only,
        cpu_threads=args.cpu_threads,
        cuda_memory_fraction=args.cuda_memory_fraction,
        precision=args.precision,
        solvent=args.solvent,
    )
    worker.load()

    service = WorkerService(worker)
    server = build_transport(args.transport, host=args.host, port=args.port, service=service)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

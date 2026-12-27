import asyncio
import argparse
import json
import os
import sys

DEFAULT_CONFIG = {
    "transport": "socket_sync",  # "socket_sync", "socket_async"
    "host": "localhost",
    "port": 8000,
}


def load_config(path: str = "server_config.json"):
    if not os.path.exists(path):
        print(f"[Launcher] Config not found at {path}, using defaults.")
        return DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        try:
            cfg = json.load(f)
        except json.JSONDecodeError as e:
            print(f"[Launcher] Failed to parse config: {e}. Using defaults.")
            return DEFAULT_CONFIG
    merged = DEFAULT_CONFIG.copy()
    merged.update(cfg)
    return merged


def run_socket_sync(host: str, port: int):
    from socket_server import RLSocketServer

    print(f"[Launcher] Starting sync socket server on {host}:{port}")
    server = RLSocketServer(host=host, port=port)
    server.start()


def run_socket_async(host: str, port: int):
    from socket_server_async import AsyncRLSocketServer

    print(f"[Launcher] Starting async socket server on {host}:{port}")
    server = AsyncRLSocketServer(host=host, port=port)
    asyncio.run(server.start())


def main():
    parser = argparse.ArgumentParser(description='Silksong PPO trainer')
    parser.add_argument('--config', default='server_config.json')
    parser.add_argument('--transport', choices=['socket_sync', 'socket_async', 'socket_parallel'])
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    import training_tracking
    training_tracking.configure(cfg.get("tracking", {}))
    transport = args.transport or cfg.get("transport", "socket_sync").lower()
    host = cfg.get("host", "localhost")
    port = args.port or int(cfg.get("port", 8000))

    if transport == 'socket_parallel':
        from socket_server_parallel import ParallelRLSocketServer
        settings = cfg.get('parallel', {})
        server = ParallelRLSocketServer(host, port,
            num_envs=args.num_envs if args.num_envs is not None else int(settings.get('num_envs', 1)),
            rollout_steps=int(settings.get('rollout_steps', 2048)),
            inference_batch_ms=float(settings.get('inference_batch_ms', 1)),
            torch_threads=int(settings.get('torch_threads', 1)),
            device=settings.get('device', 'cpu'))
        try:
            asyncio.run(server.start())
        except KeyboardInterrupt:
            pass
    elif transport == "socket_sync":
        run_socket_sync(host, port)
    elif transport == "socket_async":
        run_socket_async(host, port)
    else:
        print(f"[Launcher] Unknown transport '{transport}'. Expected socket_sync, socket_async or socket_parallel.")
        sys.exit(1)


if __name__ == "__main__":
    main()


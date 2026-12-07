#!/usr/bin/env python3
"""Threadex Autonomous RunPod Fleet Manager.

Zero-Touch Deployment:
1. Rents 1 to 8 GPU pods (e.g. RTX 4090 / A5000 / A6000) on RunPod via GraphQL API.
2. Injects automatic Tailscale private mesh connection.
3. Automatically downloads and executes `run-runpod.sh` from the master server.
"""

import os
import sys
import time
import json
import argparse
import urllib.request
import urllib.error

RUNPOD_API_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_SERVER = os.getenv("THREADEX_MASTER_URL", "http://127.0.0.1:8005")

GPU_MAP = {
    "3080": "NVIDIA GeForce RTX 3080",
    "3080ti": "NVIDIA GeForce RTX 3080 Ti",
    "3090": "NVIDIA GeForce RTX 3090",
    "3090ti": "NVIDIA GeForce RTX 3090 Ti",
    "4090": "NVIDIA GeForce RTX 4090",
    "5080": "NVIDIA GeForce RTX 5080",
    "5090": "NVIDIA GeForce RTX 5090",
    "a5000": "NVIDIA RTX A5000",
    "a6000": "NVIDIA RTX A6000",
    "a40": "NVIDIA A40",
    "a100": "NVIDIA A100-SXM4-80GB",
    "h100": "NVIDIA H100 80GB HBM3",
    "h100pcie": "NVIDIA H100 PCIe",
    "h100nvl": "NVIDIA H100 NVL",
    "h200": "NVIDIA H200",
}


def get_credentials():
    api_key = os.getenv("RUNPOD_API_KEY")
    ts_key = os.getenv("TAILSCALE_AUTHKEY")

    for path in ("~/.threadex_runpod.json", "~/.telezip_runpod.json"):
        config_file = os.path.expanduser(path)
        if os.path.exists(config_file):
            try:
                with open(config_file) as f:
                    d = json.load(f)
                    api_key = api_key or d.get("runpod_api_key")
                    ts_key = ts_key or d.get("tailscale_authkey")
            except Exception:
                pass

    return api_key, ts_key


def save_credentials(api_key: str = "", ts_key: str = ""):
    config_file = os.path.expanduser("~/.threadex_runpod.json")
    existing_api, existing_ts = get_credentials()
    api = api_key or existing_api or ""
    ts = ts_key or existing_ts or ""
    with open(config_file, "w") as f:
        json.dump({"runpod_api_key": api, "tailscale_authkey": ts}, f, indent=2)
    os.chmod(config_file, 0o600)
    print(f"✓ Saved credentials to {config_file}")


def gql_query(api_key: str, query: str, variables: dict = None) -> dict:
    url = f"{RUNPOD_API_URL}?api_key={api_key}"
    payload = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode())
            if "errors" in res:
                raise RuntimeError(f"GraphQL Error: {res['errors']}")
            return res.get("data", {})
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode()
        raise RuntimeError(f"HTTP {e.code}: {err_msg}")


def launch_pod(api_key: str, ts_key: str, gpu: str, cloud_type: str = "ALL", server_url: str = DEFAULT_SERVER, name_suffix: str = ""):
    gpu_id = GPU_MAP.get(gpu.lower(), gpu)

    # Startup command to install tailscale, run tailscaled daemon in userspace networking, and stream worker
    startup_script = (
        f"apt-get update -y && apt-get install -y curl && "
        f"curl -fsSL https://tailscale.com/install.sh | sh && "
        f"(tailscaled --tun=userspace-networking --socks5-server=localhost:1055 --outbound-http-proxy-listen=localhost:1055 >/tmp/tailscaled.log 2>&1 &) && "
        f"sleep 3 && "
        f"tailscale up --authkey={ts_key} --ssh --hostname=runpod-{gpu.lower()}{name_suffix} && "
        f"export SERVER={server_url} && "
        f"for i in $(seq 1 15); do curl -sS -f --proxy http://localhost:1055 {server_url}/v4/run-runpod.sh -o /runpod.sh && break || sleep 2; done && "
        f"bash /runpod.sh"
    )

    mutation = """
    mutation ($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        desiredStatus
        imageName
        machineId
        costPerHr
      }
    }
    """

    pod_name = f"telezip-v3-{gpu.lower()}{name_suffix}"
    input_payload = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "gpuTypeId": gpu_id,
        "name": pod_name,
        "imageName": DEFAULT_IMAGE,
        "containerDiskInGb": 20,
        "volumeInGb": 0,
        "startSsh": False,
        "dockerArgs": f"bash -c '{startup_script}'"
    }

    res = gql_query(api_key, mutation, {"input": input_payload})
    pod = res.get("podFindAndDeployOnDemand")
    print(f"  ✓ Pod {pod['id']} deployed! ({pod_name}) - ${pod.get('costPerHr')}/hr")
    return pod["id"]


def list_pods(api_key: str):
    query = """
    query {
      myself {
        pods {
          id
          name
          runtime {
            uptimeInSeconds
            gpus {
              id
              gpuUtilPercent
              memoryUtilPercent
            }
          }
          costPerHr
          desiredStatus
        }
      }
    }
    """
    res = gql_query(api_key, query)
    pods = res.get("myself", {}).get("pods", [])
    if not pods:
        print("No active RunPod pods found.")
        return []

    print(f"\nActive RunPod Pods ({len(pods)}):")
    print("-" * 75)
    total_cost = 0.0
    for p in pods:
        cost = p.get("costPerHr", 0.0)
        total_cost += cost
        uptime_min = (p.get("runtime", {}) or {}).get("uptimeInSeconds", 0) / 60
        status = p.get("desiredStatus", "UNKNOWN")
        print(f"• ID: {p['id']} | Name: {p['name']} | Status: {status} | ${cost:.2f}/hr | Uptime: {uptime_min:.1f}m")
    print("-" * 75)
    print(f"Total Fleet Cost: ${total_cost:.2f}/hr")
    return pods


def terminate_pod(api_key: str, pod_id: str):
    mutation = """
    mutation ($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    gql_query(api_key, mutation, {"input": {"podId": pod_id}})
    print(f"✓ Terminated pod {pod_id}. Billing stopped.")


def terminate_all(api_key: str):
    pods = list_pods(api_key)
    for p in pods:
        terminate_pod(api_key, p["id"])


def main():
    parser = argparse.ArgumentParser(description="TeleZip V3: Autonomous RunPod Fleet Manager")
    subparsers = parser.add_subparsers(dest="action")

    # config
    p_cfg = subparsers.add_parser("config", help="Save RunPod API key and Tailscale Auth Key")
    p_cfg.add_argument("--api-key", default="", help="RunPod API Key")
    p_cfg.add_argument("--tailscale-key", default="", help="Tailscale Auth Key (ephemeral recommended)")

    # launch
    p_launch = subparsers.add_parser("launch", help="Launch 1 or more RunPod GPU workers")
    p_launch.add_argument("--gpu", default="4090", choices=list(GPU_MAP.keys()), help="GPU type")
    p_launch.add_argument("--count", type=int, default=1, help="Number of pods to launch (e.g. 4 or 6)")
    p_launch.add_argument("--server", default=DEFAULT_SERVER, help="TeleZip server URL (Tailscale IP)")
    p_launch.add_argument("--cloud-type", default="ALL", choices=["ALL", "SECURE", "COMMUNITY"], help="RunPod Cloud type")

    # list
    subparsers.add_parser("list", help="List active pods and hourly cost")

    # stop
    p_stop = subparsers.add_parser("stop", help="Terminate a specific pod")
    p_stop.add_argument("pod_id", help="Pod ID to terminate")

    # stop-all
    subparsers.add_parser("stop-all", help="Terminate ALL active RunPod pods")

    args = parser.parse_args()

    if args.action == "config":
        save_credentials(args.api_key, args.tailscale_key)
        return

    api_key, ts_key = get_credentials()
    if not api_key:
        print("❌ Error: RunPod API key not found.")
        print("Run: python3 runpod_manager.py config --api-key YOUR_KEY --tailscale-key YOUR_TS_KEY")
        sys.exit(1)

    if args.action == "launch":
        if not ts_key:
            print("❌ Error: No Tailscale auth key found.")
            print("Get one from: https://login.tailscale.com/admin/settings/keys")
            print("Save with: python3 runpod_manager.py config --api-key ... --tailscale-key ...")
            sys.exit(1)

        print("=" * 70)
        print(f"🚀 Deploying Fleet of {args.count}x {args.gpu.upper()} Pods to RunPod...")
        print(f"  Target Server: {args.server} (Tailscale)")
        print(f"  Cloud Type:    {args.cloud_type}")
        print("=" * 70)

        for i in range(args.count):
            suffix = f"-{i+1}" if args.count > 1 else ""
            launch_pod(api_key, ts_key, args.gpu, cloud_type=args.cloud_type, server_url=args.server, name_suffix=suffix)
            time.sleep(1)

        print("\n✨ All pods requested! They will join Tailscale and start automatically.")
        print(f"Check server progress at: {args.server}/status")

    elif args.action == "list":
        list_pods(api_key)

    elif args.action == "stop":
        terminate_pod(api_key, args.pod_id)

    elif args.action == "stop-all":
        terminate_all(api_key)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()

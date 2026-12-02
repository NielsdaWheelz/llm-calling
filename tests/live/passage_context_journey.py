"""Temporary qualification through the real worker socket and configured providers."""

import argparse
import base64
import hashlib
import json
import os
import pty
import random
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4


def call(path, request):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(30)
        sock.connect(str(path))
        sock.sendall(json.dumps(request).encode() + b"\n")
        with sock.makefile("rb") as stream:
            line = stream.readline()
    return json.loads(line) if line else {"state": "no_receipt"}


def wait(read, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = read()
        if value:
            return value
        time.sleep(0.15)
    raise RuntimeError("the provider fixture did not advance")


def qualify(worker, provider, model, *, catalogue=False, capacity=False):
    with tempfile.TemporaryDirectory(prefix="skid-ask-", dir="/tmp") as tmp:
        root = Path(tmp)
        results = root / "jobs"
        results.mkdir(mode=0o700)
        aside = str(uuid4())
        worker_key = hashlib.sha256(f"review aside {aside}".encode()).digest()[:16]
        path = root / base64.urlsafe_b64encode(worker_key).decode().rstrip("=")
        ptm, pts = pty.openpty()
        argv = [worker, provider, "--socket", str(path), "--results", str(results)]
        if model:
            argv += ["--model", model]
        proc = subprocess.Popen(argv, stdin=pts, stdout=pts, stderr=pts, cwd=root)
        try:

            def ready():
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"{provider} worker exited before readiness: {os.read(ptm, 8000)!r}"
                    )
                if path.exists():
                    return call(path, {"op": "review-controls"})

            status = wait(ready)
            assert status["state"] == "idle", status
            thread = status["thread"]
            if catalogue:
                choices = call(path, {"op": "review-models", "thread": thread})
                destination = call(path, {"op": "review-destination", "thread": thread})
                assert (
                    choices["state"] == "ready"
                    and choices["thread"] == thread
                    and choices["models"]
                ), choices
                assert destination["model_confirmed"] and destination["thread"] == thread, (
                    destination
                )
                empty = call(path, {"op": "review_history", "thread": thread})
                assert empty["blocks"] == [], empty
                print(
                    json.dumps(
                        {
                            "provider": provider,
                            "requested": model,
                            "effective": destination["model"],
                            "models": choices["models"],
                            "turns_created": 0,
                        }
                    )
                )
                return
            action = str(uuid4())
            text = (
                "BEGIN MARK: orange-avocet\n"
                + "ordinary projected tool result.\n" * 2500
                + "MIDDLE MARK: quartz-beaver\n"
                + "ordinary projected tool result.\n" * 2500
                + "END MARK: lilac-caiman\n"
                + "Return the values of the BEGIN, MIDDLE and END MARK, in order. No tools."
            ).encode()
            if capacity:
                text = b"Reply received. Synthetic capacity input follows.\n" + base64.b64encode(
                    random.Random(91218).randbytes(625000)
                )
            assert len(text) > 128 * 1024
            manifest = {
                "actionId": action,
                "length": len(text),
                "sha256": hashlib.sha256(text).hexdigest(),
                "destination": {"provider": provider.capitalize(), "model": model or ""},
            }
            destination = call(path, {"op": "review-destination", "thread": thread})
            reference = {
                "asideId": aside,
                "manifest": manifest,
                "effectiveModel": destination.get("model") or "baseline",
            }
            req = {
                "op": "review-input",
                "action_id": action,
                "thread": thread,
                "scope": "child",
                "mode": "direct",
                "want_result": True,
                "sealed_input": reference,
            }
            stage = root / "review-passages" / "staged" / aside
            stage.mkdir(parents=True, mode=0o700)
            for path_part, data in (
                (".input", text),
                (".json", json.dumps({"manifest": manifest, "sealed": True}).encode()),
            ):
                item = stage / (action + path_part)
                item.touch(mode=0o600)
                item.write_bytes(data)
            if destination.get("state") == "ready":
                bad = stage / (action + ".input")
                bad.write_bytes(text[:-1] + b"!")
                refused = call(path, req)
                assert (
                    refused.get("state") == "refused"
                    and refused["reason"] == "sealed_input_invalid"
                ), refused
                bad.write_bytes(text)
                assert call(path, req) == refused
                action = str(uuid4())
                req["action_id"] = action
                manifest["actionId"] = action
                for path_part, data in (
                    (".input", text),
                    (".json", json.dumps({"manifest": manifest, "sealed": True}).encode()),
                ):
                    item = stage / (action + path_part)
                    item.touch(mode=0o600)
                    item.write_bytes(data)
            receipt = call(path, req)
            assert receipt.get("state") in ("accepted", "refused"), (provider, receipt)
            if receipt["state"] == "refused":
                assert receipt.get("reason") == "capacity_refused", (provider, receipt)
                print(provider, "explicit capacity refusal")
                return
            assert receipt.get("actual_root"), receipt
            result_path = results / f"review-{action}.result"
            result = wait(lambda: result_path.read_bytes() if result_path.exists() else None, 120)
            header, payload = result.split(b"\n", 1)
            if capacity:
                status = json.loads(header)
                assert status["state"] == "failed" and status["reason"] == "capacity_refused", (
                    status
                )
                print(
                    json.dumps(
                        {
                            "provider": provider,
                            "model": destination["model"],
                            "bytes": len(text),
                            "thread": thread,
                            "action": action,
                            "receipt": receipt["state"],
                            "outcome": status["reason"],
                        }
                    )
                )
                return
            assert json.loads(header)["state"] == "answered", header
            assert all(
                s in payload for s in (b"orange-avocet", b"quartz-beaver", b"lilac-caiman")
            ), payload
            replay = call(path, req)
            assert (
                replay["state"] == receipt["state"]
                and replay["actual_root"] == receipt["actual_root"]
            ), (receipt, replay)
            entries = {}
            cursor = ""
            while True:
                current = call(path, {"op": "review_history", "thread": thread, "cursor": cursor})
                for block in current["blocks"]:
                    source = block["source"]
                    if source["itemKind"] in ("user", "userMessage"):
                        entries.setdefault(source["item"], []).append(block["visibleText"])
                cursor = current["next_cursor"]
                if not cursor:
                    break
            assert len(entries) == 1, entries.keys()
            actual = "".join(next(iter(entries.values()))).encode()
            assert actual == text, (len(actual), len(text))
            print(
                json.dumps(
                    {
                        "provider": provider,
                        "model": destination["model"],
                        "thread": thread,
                        "action": action,
                        "root": replay["actual_root"],
                        "bytes": len(text),
                        "sha256": hashlib.sha256(actual).hexdigest(),
                        "corrupt_custody": "refused before provider",
                        "send_effects": len(entries),
                        "sentinels": 3,
                    }
                )
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            os.close(ptm)
            os.close(pts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", required=True)
    cli.add_argument("--provider", choices=("codex", "claude"), required=True)
    cli.add_argument("--model")
    cli.add_argument("--catalogue", action="store_true")
    cli.add_argument("--capacity", action="store_true")
    opts = cli.parse_args()
    qualify(
        opts.worker, opts.provider, opts.model, catalogue=opts.catalogue, capacity=opts.capacity
    )

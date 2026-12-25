#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="shop-support-ai-agent:sandbox"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "[1/3] Building hardened sandbox image (${IMAGE_NAME})..."
docker build -t "${IMAGE_NAME}" "${PROJECT_DIR}" >/dev/null

echo "[2/3] Running isolation checks inside container (non-root, read-only rootfs, cap-drop ALL, no host mounts)..."
docker run --rm \
  --read-only \
  --user 10001:10001 \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --pids-limit=128 \
  --memory=512m \
  --network=none \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m,uid=10001,gid=10001 \
  --tmpfs /data:rw,nosuid,size=64m,uid=10001,gid=10001 \
  "${IMAGE_NAME}" \
  python -c '
import os, pathlib, sqlite3, subprocess

results = {}

# 1. Non-root user check
uid = os.getuid()
assert uid == 10001, f"Expected non-root uid 10001, got {uid}"
results["non_root_uid"] = uid

# 2. Read-only /app check
try:
    pathlib.Path("/app/pwned.txt").write_text("x")
    raise AssertionError("/app should be read-only!")
except OSError as exc:
    results["readonly_app_blocked"] = type(exc).__name__

# 3. Read-only /etc check
try:
    pathlib.Path("/etc/pwned.txt").write_text("x")
    raise AssertionError("/etc should be read-only!")
except OSError as exc:
    results["readonly_etc_blocked"] = type(exc).__name__

# 4. Host secrets / home directory unavailable
try:
    root_ssh_accessible = pathlib.Path("/root/.ssh").exists()
except PermissionError:
    root_ssh_accessible = False
users_absent = not pathlib.Path("/Users").exists()
assert (not root_ssh_accessible) and users_absent, "Host paths should not be visible"
results["host_paths_blocked"] = True

# 5. No-exec tmpfs check
tmp_script = pathlib.Path("/tmp/test_exec.sh")
tmp_script.write_text("#!/bin/sh\necho ok\n")
os.chmod(tmp_script, 0o755)
try:
    subprocess.run([str(tmp_script)], check=True)
    raise AssertionError("/tmp should be noexec!")
except PermissionError as exc:
    results["noexec_tmp_blocked"] = type(exc).__name__

# 6. Only /data is writable for shop.db initialization
db_path = pathlib.Path("/data/shop.db")
conn = sqlite3.connect(db_path)
conn.executescript(pathlib.Path("/app/shop/shop.sql").read_text(encoding="utf-8"))
count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
assert count == 120, f"Expected 120 orders, got {count}"
results["data_sqlite_ok_orders"] = count

# 7. Network isolation (--network=none) check
import socket
try:
    socket.create_connection(("1.1.1.1", 80), timeout=1)
    raise AssertionError("Network should be disabled!")
except OSError as exc:
    results["network_none_blocked"] = type(exc).__name__

print("SANDBOX CHECKS PASSED:", results)
'

echo "[3/3] Sandbox verification succeeded."

"""Submit a private training package from an interactive terminal to personal CVL storage."""
import argparse
import base64
import hashlib
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def remote_script(job, digest, training):
    marker, epochs = ("P0_COMPLETE", 50) if job.startswith("p0-") else ("B32_COMPLETE", 30)
    return f"""set -euo pipefail
umask 077
cd "$HOME/age-thesis/jobs"
test -O .
mkdir -m 700 {job}
cd {job}
echo 'Receiving inputs for {job}'
cat > private-inputs.tgz
echo '{digest}  private-inputs.tgz' > input.sha256
sha256sum -c input.sha256
printf '%s' '{encoded(training)}' | base64 -d > launch.sh
bash -n launch.sh
nohup bash -c 'bash launch.sh; echo $? > launch.exit' </dev/null > progress.log 2>&1 &
echo "CVL launcher started, PID $!"
line=1
while true; do
    count=$(wc -l < progress.log)
    if (( count >= line )); then
        sed -n "${{line}},${{count}}p" progress.log
        line=$((count+1))
    fi
    if test -s launch.exit; then
        tail -n +$line progress.log
        if ! grep -Fxq {marker} progress.log; then
            echo CVL_LAUNCHER_STOPPED
            if test -s train.log; then
                grep -E '^[A-Za-z]+(Error|Exception):' train.log | cut -d: -f1 | tail -2 || true
            fi
            exit 1
        fi
        break
    fi
    sleep 5
done
epoch=$(python3 -c 'import json; print("%02d"%json.load(open("selected.json"))["epoch"])')
echo CVL_RESULT_ARCHIVE
tar cf - selected.json run.json snapshots/epoch-{epochs}/history.json "snapshots/epoch-$epoch/weights.pt"
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("records", type=Path)
    parser.add_argument("--mobileage-p0", action="store_true")
    args = parser.parse_args()
    private = Path(__file__).resolve().parents[2] / "out"
    if not args.records.resolve().is_relative_to(private.resolve()):
        sys.exit("Store checkpoints and logs under out/")
    if not re.fullmatch(r"[a-z][a-z0-9-]*@[a-zA-Z0-9.-]+", args.target):
        sys.exit("Invalid SSH target")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != args.sha256:
            sys.exit("Input checksum mismatch")
    prefix = "p0-train-" if args.mobileage_p0 else "rapl-train-"
    job = prefix + time.strftime("%Y%m%d%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    args.records.mkdir(mode=0o700, exist_ok=False)
    (args.records / "job.txt").write_text(job)
    code = Path(__file__).with_name("rapl_train.sh").read_text(encoding="utf-8").encode()
    script = remote_script(job, args.sha256, code)
    command = 'bash -c "$(printf %s ' + encoded(script.encode()) + ' | base64 -d)"'
    ssh = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519",
           "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "ServerAliveInterval=30",
           "-o", "ConnectTimeout=20", args.target, command]
    print("Sign in to CVL for", job, flush=True)
    with args.archive.open("rb") as stream, (args.records / "progress.log").open("xb") as log:
        with subprocess.Popen(ssh, stdin=stream, stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                if line.rstrip() == b"CVL_RESULT_ARCHIVE":
                    with (args.records / "result.tar").open("xb") as result:
                        while block := proc.stdout.read(1024 * 1024):
                            result.write(block)
                    break
                log.write(line)
                log.flush()
                print(line.decode(errors="replace").rstrip(), flush=True)
            status = proc.wait()
    (args.records / "ssh.exit").write_text(str(status))
    sys.exit(status)


if __name__ == "__main__":
    main()

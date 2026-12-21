"""Render a self-contained, data-free smoke job for bash on the CVL login host."""
import base64
import io
import subprocess
import sys
import tarfile
from pathlib import Path

PIN = "768f63e64abd3791833bb2c2166ba43e6225c83f"
IMAGE = "abrainone/ai-linux@sha256:ceb872d267db2571b2d2e8c2704583f1c45872f4955de3490897a142f631e973"


def payload(source):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        for name in ("model/IR50.py", "model/networks.py", "utils.py"):
            code = subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{name}"])
            info = tarfile.TarInfo(name)
            info.size = len(code)
            bundle.addfile(info, io.BytesIO(code))
        bundle.add(Path(__file__).with_name("rapl_smoke.py"), arcname="smoke.py", recursive=False)
    return base64.b64encode(archive.getvalue()).decode("ascii")


if __name__ == "__main__":
    print(r'''set -euo pipefail
umask 077
ns=$(id -un)
uid=$(id -u)
gid=$(id -g)
[[ "$ns" =~ ^[a-z][a-z0-9-]*$ && $uid -gt 0 && $gid -gt 0 ]]
[[ $(kubectl config current-context) == "$ns-context" ]]
[[ $(kubectl config view --minify -o 'jsonpath={..namespace}') == "$ns" ]]
k() { kubectl --request-timeout=30s -n "$ns" "$@"; }
job=rapl-smoke-$(date -u +%Y%m%d%H%M%S)-$$
dir=$HOME/age-thesis/jobs/$job
mkdir "$dir"
cd "$dir"
echo "Job $job"
cat > job.yaml <<YAML
apiVersion: batch/v1
kind: Job
metadata:
  name: $job
  namespace: $ns
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 900
  ttlSecondsAfterFinished: 86400
  template:
    spec:
      restartPolicy: Never
      automountServiceAccountToken: false
      enableServiceLinks: false
      securityContext:
        runAsNonRoot: true
        runAsUser: $uid
        runAsGroup: $gid
        seccompProfile: {type: RuntimeDefault}
      containers:
        - name: smoke
          image: __IMAGE__
          workingDir: /tmp
          securityContext:
            allowPrivilegeEscalation: false
            capabilities: {drop: ["ALL"]}
          resources:
            requests: {cpu: "2", memory: 8Gi, nvidia.com/gpu: "1"}
            limits: {cpu: "4", memory: 12Gi, nvidia.com/gpu: "1"}
          env:
            - {name: HOME, value: /tmp}
            - {name: PYTHONHASHSEED, value: "123"}
            - {name: OMP_NUM_THREADS, value: "2"}
          command: ["/bin/bash", "-c"]
          args:
            - |
              set -euo pipefail
              mkdir /tmp/check
              cd /tmp/check
              printf '%s' '__BUNDLE__' | base64 -d | tar xzf -
              python3 -B -u smoke.py
YAML
k create --dry-run=server -f job.yaml
k create -f job.yaml
for attempt in {1..100}; do
    state=$(k get job "$job" -o 'jsonpath={range .status.conditions[?(@.status=="True")]}{.type}{" "}{end}')
    case "$state" in *Complete*|*Failed*) break ;; esac
    if (( attempt % 6 == 1 )); then k get pods -l "job-name=$job"; fi
    sleep 10
done
k get job "$job"
k logs "job/$job" | tee smoke.log
[[ "$state" == *Complete* ]]
echo RAPL_SMOKE_OK
'''.replace("__IMAGE__", IMAGE).replace("__BUNDLE__", payload(sys.argv[1])))

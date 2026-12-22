#!/usr/bin/env bash
# Shared CVL transport for the RAPL and MobileAgeNet P0 training runners.
set -euo pipefail
umask 077
ns=$(id -un)
uid=$(id -u)
gid=$(id -g)
[[ "$ns" =~ ^[a-z][a-z0-9-]*$ && $uid -gt 0 && $gid -gt 0 ]]
[[ $(kubectl config current-context) == "$ns-context" ]]
[[ $(kubectl config view --minify -o 'jsonpath={..namespace}') == "$ns" ]]
[[ "$PWD" == "$HOME/age-thesis/jobs/"* && -O . && $(stat -c %a .) == 700 ]]
job=${PWD##*/}
[[ "$job" =~ ^(rapl|p0)-train-[a-z0-9-]+$ && ! -e job.yaml ]]
epochs=30
seed=123
command='python3 -B -u runner.py train inputs images ir50_imdb.pt result'
artifacts=(weights.pt features.pt errors.csv)
if [[ "$job" == p0-* ]]; then
    epochs=50
    seed=20261208
    command='CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -B -u -m ab.nn.util.mobileage_p0 .'
    artifacts=(weights.pt)
    previous="$HOME/age-thesis/jobs/rapl-train-20261221180109-dee2af/private-inputs.tgz"
    [[ -O "$previous" && ! -L "$previous" ]]
    echo "02ad710649b41295c2626df1e6413e4b98c741e6c570c79a920195295e0f6dc8  $previous" | sha256sum -c - --status
    echo REVIEWED_ARCHIVE_OK
fi
[[ $(df -Pk . | awk 'END {print $4}') -gt 8388608 ]]
sha256sum -c input.sha256
k() { kubectl -n "$ns" --request-timeout=180s "$@"; }
k auth can-i create jobs.batch
k auth can-i create pods --subresource=exec
cat > job.yaml <<YAML
apiVersion: batch/v1
kind: Job
metadata:
  name: $job
  namespace: $ns
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 21600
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
      volumes:
        - name: shm
          emptyDir: {medium: Memory, sizeLimit: 1Gi}
        - name: private
          emptyDir: {sizeLimit: 20Gi}
      containers:
        - name: train
          image: abrainone/ai-linux@sha256:ceb872d267db2571b2d2e8c2704583f1c45872f4955de3490897a142f631e973
          workingDir: /work
          volumeMounts:
            - {name: shm, mountPath: /dev/shm}
            - {name: private, mountPath: /work}
          securityContext:
            allowPrivilegeEscalation: false
            capabilities: {drop: ["ALL"]}
          resources:
            requests: {cpu: "4", memory: 12Gi, ephemeral-storage: 17Gi, nvidia.com/gpu: "1"}
            limits: {cpu: "6", memory: 16Gi, ephemeral-storage: 22Gi, nvidia.com/gpu: "1"}
          env:
            - {name: HOME, value: /work}
            - {name: PYTHONHASHSEED, value: "$seed"}
            - {name: OMP_NUM_THREADS, value: "2"}
            - {name: HF_HUB_OFFLINE, value: "1"}
          command: ["/bin/bash", "-c"]
          args:
            - |
              set -euo pipefail
              umask 077
              for i in {1..300}; do test ! -f ready || break; sleep 2; done
              test -f ready
              rc=0
              $command > train.log 2>&1 || rc=1
              echo \$rc > exit-code
              for i in {1..900}; do test ! -f persisted || break; sleep 2; done
              test -f persisted && exit \$rc
              exit 2
YAML
k create --dry-run=server -f job.yaml
k create -f job.yaml
for i in {1..60}; do
    pod=$(k get pods -l "job-name=$job" -o jsonpath='{.items[*].metadata.name}')
    [[ -z "$pod" ]] || break
    sleep 2
done
[[ "$pod" == "$job"-* && "$pod" != *" "* ]]
echo "$pod" > pod.txt
kubectl -n "$ns" wait --timeout=3600s --for=condition=Ready "pod/$pod"
worker() { k exec "$pod" -- "$@"; }
worker df -h /work /dev/shm
worker nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
k exec -i "$pod" -- sh -c 'umask 077; cat > private-inputs.tgz' < private-inputs.tgz
k exec -i "$pod" -- sha256sum -c - < input.sha256
worker tar xzf private-inputs.tgz
if [[ "$job" == p0-* ]]; then
    worker python3 -B -c 'import importlib.util, pathlib, sys
spec = importlib.util.find_spec("ab")
if spec is None or spec.origin != "/work/ab/__init__.py": sys.exit("Wrong package")
from ab.nn.util import mobileage_p0 as p
if pathlib.Path(p.__file__) != pathlib.Path("/work/ab/nn/util/mobileage_p0.py"): sys.exit("Wrong runner")
print("P0_IMPORT_OK")'
    python3 - "$previous" <<'PY' | k exec -i "$pod" -- tar xf -
import sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as src, tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as dst:
    for member in src:
        if member.isfile() and member.name.startswith("images/"):
            dst.addfile(member, src.extractfile(member))
PY
fi
worker touch ready
echo TRAIN_STARTED
mkdir snapshots

# Transfer binary artifacts through the Kubernetes exec channel, never through Pod logs.
save_file() {
    local src=$1 dest=$2 expected attempt
    for attempt in 1 2 3; do
        if expected=$(worker sha256sum "$src") && worker cat "$src" > "$dest.part" &&
           [[ "$(sha256sum "$dest.part" | cut -d' ' -f1)" == "${expected%% *}" ]]; then
            mv "$dest.part" "$dest"
            echo "${expected%% *}  $dest" >> checksums.log
            return
        fi
        sleep 3
    done
    echo "Persistence failed for $src" >&2
    return 1
}
for (( epoch=1; epoch<=epochs; epoch++ )); do
    printf -v folder "epoch-%02d" "$epoch"
    while ! worker test -f "result/$folder/history.json" 2>/dev/null; do
        if worker test -f exit-code 2>/dev/null; then
            save_file train.log train.log
            echo TRAIN_STOPPED_EARLY
            worker touch persisted
            exit 1
        fi
        if ! k get pod "$pod" -o jsonpath='{.status.phase}' | grep -q Running; then exit 1; fi
        sleep 10
    done
    if [[ $epoch == 1 ]]; then save_file result/run.json run.json; cat run.json; fi
    mkdir "snapshots/$folder"
    save_file "result/$folder/history.json" "snapshots/$folder/history.json"
    python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))[-1]))' "snapshots/$folder/history.json"
    if worker test -f "result/$folder/weights.pt" 2>/dev/null; then
        for file in "${artifacts[@]}"; do
            save_file "result/$folder/$file" "snapshots/$folder/$file"
        done
    fi
    # Keep one rolling recovery state and every improved model in this new run.
    save_file "result/$folder/resume.pt" latest.pt
    echo "$epoch" > latest.epoch
    worker cat train.log > train.log.partial && mv train.log.partial train.log
    echo "PERSISTED $epoch"
done
for i in {1..90}; do
    if worker test -f result/selected.json 2>/dev/null; then break; fi
    if worker test -f exit-code 2>/dev/null; then break; fi
    sleep 2
done
save_file result/selected.json selected.json
save_file train.log train.log
python3 - <<'PY'
import json,hashlib,pathlib
winner=json.load(open("selected.json"))
epoch=winner["epoch"]
path=pathlib.Path(f"snapshots/epoch-{epoch:02d}/weights.pt")
if hashlib.sha256(path.read_bytes()).hexdigest()!=winner["sha256"]:
    raise ValueError("Selected weights differ")
print(json.dumps(winner))
PY
worker touch persisted
kubectl -n "$ns" wait --timeout=180s --for=condition=complete "job/$job"
if [[ "$job" == p0-* ]]; then echo P0_COMPLETE; else echo B32_COMPLETE; fi

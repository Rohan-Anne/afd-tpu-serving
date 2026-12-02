# Shared settings for the colocated baseline. Sourced by the other scripts.
# Change the baseline here, not in the individual scripts.

PROJECT="${PROJECT:-cs5470-fa26-team27}"
BUCKET="${BUCKET:-gs://cs5470-fa26-team27-data}"
BUCKET_PREFIX="${BUCKET_PREFIX:-colocated}"

# Pinned so reruns get the same build. v0.32.0 was :latest on 2026-11-02.
IMAGE="${IMAGE:-vllm/vllm-torchtpu:v0.32.0@sha256:2c7a81cd62716779b1a4491e11c2758fa2e76196b40178260c85115e4ff7298e}"

# Project-wide chip limits from the course rules.
MAX_V6E_CHIPS="${MAX_V6E_CHIPS:-8}"
MAX_V5P_CHIPS="${MAX_V5P_CHIPS:-8}"

# Boot disk. The model is 61 GB and the compile cache for two layouts reached
# 112 GB, which filled a 200 GB disk.
DISK_GB="${DISK_GB:-300}"

# Save the compile cache to the bucket and restore it on the next VM. Off by
# default: it is ~112 GB, costs transfer fees across regions, and a cold
# start only takes 13-16 minutes (issue #1644: warm starts barely help).
KEEP_CACHE="${KEEP_CACHE:-false}"

# Times each concurrency sweep runs per layout, to show run-to-run noise.
REPEATS="${REPEATS:-2}"

# Concurrency for the separate profiled run (vm_baseline.sh). smoke disables it.
# Raise it (e.g. 128) to profile at high load; see AFD_PROFILE.md.
PROFILE_CONCURRENCY="${PROFILE_CONCURRENCY:-16}"

# SWEEP=0 skips the concurrency sweep. GSM8K/SHAREGPT toggle the accuracy and
# real-text points. Set GSM8K=0 REPEATS=0 for a profile-only session.
SWEEP="${SWEEP:-1}"
GSM8K="${GSM8K:-1}"
SHAREGPT="${SHAREGPT:-0}"

# Prompts for the profiled run (default: 2x the concurrency, two waves).
PROFILE_PROMPTS="${PROFILE_PROMPTS:-}"


# Directory on the VM that holds the compile cache, HF weights, results, and logs.
VM_WORKDIR="${VM_WORKDIR:-/opt/afd}"

# Each run's results, profiles, logs, and status go under runs/<run id>/ so
# runs never overwrite each other. The compile cache is shared across runs.
RUNS_URI="$BUCKET/$BUCKET_PREFIX/runs"
CACHE_URI="$BUCKET/$BUCKET_PREFIX/cache"

# Write the settings in effect (including environment overrides) to FILE, so
# the VM uses the same values as the laptop that launched it.
write_config_snapshot() {
  {
    echo "# Snapshot of scripts/config.sh values, written $(date '+%F %T %Z')"
    for v in PROJECT BUCKET BUCKET_PREFIX IMAGE MAX_V6E_CHIPS MAX_V5P_CHIPS DISK_GB KEEP_CACHE REPEATS PROFILE_CONCURRENCY PROFILE_PROMPTS SWEEP GSM8K SHAREGPT VM_WORKDIR; do
      printf '%s=%q\n' "$v" "${!v}"
    done
    echo 'RUNS_URI="$BUCKET/$BUCKET_PREFIX/runs"'
    echo 'CACHE_URI="$BUCKET/$BUCKET_PREFIX/cache"'
    echo 'vm_run_id() { cat "$VM_WORKDIR/run_id"; }'
  } > "$1"
}

# On the VM: the run id chosen when the run was set up.
vm_run_id() { cat "$VM_WORKDIR/run_id"; }

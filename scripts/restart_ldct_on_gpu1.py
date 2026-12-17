"""Stop this user's GPU 1 compute processes and resume an interrupted LDCT job."""

import argparse
import errno
import os
from pathlib import Path
import signal
import subprocess
import time


def query_gpu(fields, kind):
    result = subprocess.run(
        ["nvidia-smi", "-i", "1", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return result.stdout.splitlines()


def job_group_members(job, launcher):
    rows = subprocess.run(
        ["ps", "-u", str(os.geteuid()), "-o", "pid=,pgid=,sid="],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    processes = [tuple(map(int, row.split())) for row in rows]
    groups = set()
    for pid, group, session in processes:
        if pid != group or pid != session:
            continue
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
        except (OSError, UnicodeError):
            continue
        if (len(command) >= 6 and Path(command[1]).resolve() == launcher
                and command[3:5] == ["--worker", "hard_patches"]
                and Path(command[5]).resolve() == job):
            groups.add(group)
    return {pid for pid, group, session in processes if group == session and group in groups}


def process_identity(pid):
    proc = Path(f"/proc/{pid}")
    try:
        fields = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()
        if fields[0] != b"Z":
            return proc.stat().st_uid, fields[19]
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def stop_owned_processes(pids):
    pending = {}
    use_pidfd = hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")
    for pid in sorted(pids):
        identity = process_identity(pid)
        if identity is None:
            continue
        if identity[0] != os.geteuid():
            print(f"Leaving PID {pid} owned by another account.", flush=True)
            continue
        fd = None
        try:
            if use_pidfd:
                try:
                    fd = os.pidfd_open(pid)
                except OSError as error:
                    if error.errno != errno.ENOSYS:
                        raise
            if process_identity(pid) != identity:
                continue
            if fd is None:
                os.kill(pid, signal.SIGTERM)
            else:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            print(f"Sent SIGTERM to my PID {pid}.", flush=True)
            pending[pid] = identity
        except ProcessLookupError:
            continue
        finally:
            if fd is not None:
                os.close(fd)

    deadline = time.monotonic() + 60
    while pending:
        pending = {pid: identity for pid, identity in pending.items() if process_identity(pid) == identity}
        if not pending:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f"Still stopping PIDs {sorted(pending)}. Check their logs before retrying.")
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    baseline, job = args.baseline.resolve(strict=True), args.job.resolve(strict=True)
    launcher = Path(__file__).resolve().with_name("compare_ldct_loss.sh")
    candidate = job / "candidate"
    if (not job.name.startswith("hard_patches_comparison_")
            or baseline.name != "candidate" or baseline.parent.parent != job.parent
            or not (baseline / "model/best.pth").is_file()
            or not (candidate / "model/latest.pth").is_file()
            or (baseline / "training_manifest.csv").read_bytes() != (candidate / "training_manifest.csv").read_bytes()
            or any((job / name).exists() for name in ("baseline_eval", "candidate_eval"))):
        raise SystemExit("Expected matching baseline and interrupted hard-patches job before evaluation.")
    gpu_uuid = query_gpu("uuid", "gpu")[0].strip()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not {"1", gpu_uuid}.intersection(part.strip() for part in visible.split(",")):
        raise SystemExit("GPU 1 is outside this session's allocation.")
    compute_pids = {int(row.strip()) for row in query_gpu("pid", "compute-apps") if row.strip().isdigit()}
    pids = compute_pids | job_group_members(job, launcher)
    if pids:
        stop_owned_processes(pids)
    else:
        print("No GPU 1 compute processes or previous LDCT workers found.", flush=True)
    print("Starting GPU 1 resume launcher.", flush=True)
    subprocess.run(
        ["bash", str(launcher), str(baseline), "--resume-hard-patches", str(job)],
        env={**os.environ, "LDCT_GPU": "1", "LDCT_GPU_MAX_USED_MIB": "2048",
             "LDCT_GPU_WAIT_MINUTES": "5"},
        check=True,
    )


if __name__ == "__main__":
    main()

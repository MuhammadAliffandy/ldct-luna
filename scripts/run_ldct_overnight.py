"""Bounded unattended TCIA pilot: stage, screen, split, train, and export a morning report."""

import argparse
import csv
from datetime import datetime, time as daytime, timedelta
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_ldct_patients import split_manifest
from stage_ldct_rclone import local_source

WIB = ZoneInfo("Asia/Jakarta")


def next_morning(now=None):
    now = now or datetime.now(WIB)
    target = datetime.combine(now.date(), daytime(8), tzinfo=WIB)
    return target if target > now else target + timedelta(days=1)


def read_csv(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def keep_complete_copies(local, work):
    expected = {}
    for name in ("staging_plan.json", "counterpart_plan.json"):
        path = local / name
        if path.exists():
            for item in json.loads(path.read_text()).get("series", []):
                expected[Path(item["destination"]).resolve()] = item
    status = {}
    for folder, item in expected.items():
        count = size = 0
        for current, _, names in os.walk(folder):
            for name in names:
                path = Path(current) / name
                count += 1
                size += path.stat().st_size
        status[str(folder)] = {"complete_by_count_and_size": count == item["files"] and size == item["bytes"],
                              "expected_files": item["files"], "actual_files": count,
                              "expected_bytes": item["bytes"], "actual_bytes": size}
    inventory = json.loads((work / "inventory.json").read_text())
    for row in inventory:
        folders = {str(folder) for folder in expected if row["files"] and
                   all(Path(filename).resolve().is_relative_to(folder) for filename in row["files"])}
        complete = bool(folders) and any(status[f]["complete_by_count_and_size"] for f in folders)
        row["copy_complete_by_source_listing"] = complete
        row["eligible"] = bool(row["eligible"] and complete)
    (work / "copy_integrity.json").write_text(json.dumps(status, indent=2))
    (work / "inventory.json").write_text(json.dumps(inventory, indent=2))
    fields, rows = read_csv(work / "series.csv")
    eligible = {r["series_uid"]: r["eligible"] for r in inventory}
    for row in rows:
        row["eligible"] = eligible[row["series_uid"]]
    write_csv(work / "series.csv", fields, rows)
    return status


def idle_gpu(selection="auto", *, max_used_mib=2048):
    raw = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True, timeout=15).stdout
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if allowed is None else {s.strip() for s in allowed.split(",") if s.strip()}
    candidates = []
    for line in raw.splitlines():
        index, uid, memory, utilization = (v.strip() for v in line.split(","))
        if allowed is not None and not ({index, uid} & allowed):
            continue
        if selection != "auto" and selection not in {index, uid}:
            continue
        if float(memory) < max_used_mib and float(utilization) < 20:
            candidates.append((float(memory), index))
    return min(candidates)[1] if candidates else None


class NightRun:
    def __init__(self, args):
        self.args = args
        self.directory = args.run_dir
        self.directory.mkdir(parents=True, exist_ok=True)
        self.repo = Path(__file__).resolve().parents[1]
        self.stop_requested = False
        self.process = None
        self.env = {**os.environ, "LDCT_RCLONE_QUIET": "1", "PYTHONUNBUFFERED": "1"}
        self.env.update(ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="8", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        self.status = {"started_at_wib": datetime.now(WIB).isoformat(), "stop_at_wib": datetime.fromtimestamp(args.stop_at, WIB).isoformat(),
                       "target_patients": args.patients, "events": [], "run_dir": str(self.directory),
                       "task": "exploratory paired 3D denoising"}

    def update(self, state, **values):
        self.status.update(state=state, updated_at_wib=datetime.now(WIB).isoformat(), **values)
        path = self.directory / "status.partial.json"
        path.write_text(json.dumps(self.status, indent=2, default=str))
        path.replace(self.directory / "status.json")
        print(f"[{datetime.now(WIB).isoformat(timespec='seconds')}] {state}: {values}", flush=True)

    def stop(self, signum, frame):
        self.stop_requested = True
        if self.process and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def command(self, script, *arguments):
        return [sys.executable, "-I", "-u", str(self.repo / "scripts" / script), *map(str, arguments)]

    def step(self, name, command, deadline, attempts=1):
        for attempt in range(1, attempts + 1):
            if self.stop_requested or time.time() >= deadline:
                return False
            self.update("running", phase=name, attempt=attempt)
            event = {"step": name, "attempt": attempt, "command": command, "started_at": time.time()}
            self.status["events"].append(event)
            with (self.directory / f"{name}.log").open("a") as log:
                log.write(f"Process launch at {datetime.now(WIB).isoformat()}: {json.dumps(command)}\n")
                log.flush()
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=self.env, cwd=self.repo, start_new_session=True)
                term_at = None
                while self.process.poll() is None:
                    if (time.time() >= deadline or self.stop_requested) and term_at is None:
                        try:
                            os.killpg(self.process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        term_at = time.time()
                    if term_at is not None and time.time() - term_at > 90:
                        try:
                            os.killpg(self.process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    try:
                        self.process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                event.update(returncode=self.process.returncode, ended_at=time.time(), timed_out=term_at is not None)
                if self.process.returncode < 0:
                    event["signal"] = signal.Signals(-self.process.returncode).name
                elif self.process.returncode in (128 + signal.SIGINT, 128 + signal.SIGTERM):
                    event["signal"] = signal.Signals(self.process.returncode - 128).name
                event["elapsed_seconds"] = round(event["ended_at"]-event["started_at"], 2)
                event["log_path"] = str(self.directory / f"{name}.log")
                self.process = None
            self.update("running", last_step=event)
            if event["returncode"] == 0 and not event["timed_out"]:
                return True
            if attempt < attempts and not self.stop_requested and time.time() < deadline:
                time.sleep(5)
        return False

    def pipeline(self):
        args, work, local = self.args, self.args.work_dir, self.args.local_root
        work.mkdir(parents=True, exist_ok=True)
        if getattr(args, "existing_manifest", None):
            fields, rows = read_csv(args.existing_manifest)
            if not {"patient_id", "split", "low_image", "full_image"}.issubset(fields or []):
                raise ValueError("Existing manifest must include patient_id, split, low_image, and full_image")
            if any(r.get("split") not in {"train", "val"} for r in rows):
                raise ValueError("Existing training manifest may contain train/val only; keep test patients out")
            for row in rows:
                for key in ("low_image", "full_image"):
                    path = Path(row[key]).expanduser()
                    if not path.is_absolute():
                        path = args.existing_manifest.parent / path
                    row[key] = str(path.resolve(strict=True))
            train_ids = {r["patient_id"] for r in rows if r.get("split") == "train"}
            val_ids = {r["patient_id"] for r in rows if r.get("split") == "val"}
            if not train_ids or not val_ids or train_ids & val_ids:
                raise ValueError("Existing manifest needs disjoint nonempty train and validation patients")
            manifest = self.directory / "training_manifest.csv"
            write_csv(manifest, fields, rows)
            self.update("running", mode="existing_manifest_validation", matched_patient_ids=sorted(train_ids | val_ids),
                        training_patients=len(train_ids), validation_patients=len(val_ids),
                        source_manifest=str(args.existing_manifest), acquisition_skipped=True,
                        test_split_excluded=True)
            return self.train(manifest, smoke=False)
        if (work / "denoising_pairs.csv").exists():
            shutil.copy2(work / "denoising_pairs.csv", self.directory / "initial_accepted_pairs.csv")
        acquisition_deadline = min(args.stop_at-1800, time.time()+args.acquisition_hours*3600)
        self.step("archive_reviews", self.command("prepare_ldct_pairs.py", "--work-dir", work, "--archive-reviews-only"), acquisition_deadline)
        if shutil.disk_usage(local).free >= 30*1024**3:
            mounted = local_source(args.source)
            self.step("stage_low", self.command("stage_ldct_rclone.py", "--source", args.source, "--destination", local,
                       "--patient-limit", args.patients, *([] if mounted else ["--copy"])), acquisition_deadline, attempts=2)
            self.step("stage_full", self.command("stage_ldct_counterparts.py", "--local-root", local, "--copy",
                       *(["--include-low"] if mounted else [])), acquisition_deadline, attempts=2)
        else:
            self.update("running", acquisition_warning="Less than 30 GiB free; using existing local data")
        preparation_deadline = min(args.stop_at-900, time.time()+1800)
        inventory_ok = self.step("inventory", self.command("dgx_ldct.py", "inventory", "--root", local, "--output", work), preparation_deadline)
        prepared = False
        if inventory_ok:
            try:
                keep_complete_copies(local, work)
                converted = self.step("convert", self.command("dgx_ldct.py", "convert", "--output", work, "--dose", "all", "--limit", 0), preparation_deadline)
                if converted:
                    prepared = self.step("pair_screen", self.command("prepare_ldct_pairs.py", "--work-dir", work,
                        "--auto-screen-frame-mismatch"), preparation_deadline)
            except Exception as error:
                self.update("running", preparation_warning=f"{type(error).__name__}: {error}; trying the saved pilot manifest")
        if self.stop_requested:
            self.update("stopped", phase="preparation")
            return
        accepted = work / "denoising_pairs.csv"
        rows = read_csv(accepted)[1] if prepared else []
        ids = sorted({r["patient_id"] for r in rows})
        manifest = self.directory / "training_manifest.csv"
        smoke = len(ids) < 3
        if not smoke:
            val_count = min(4, max(1, len(ids)//5))
            split_manifest(accepted, manifest, val_count, keep_train=["C002"] if "C002" in ids else [])
            self.update("running", mode="multipatient_exploratory_validation", matched_patient_ids=ids, validation_patients=val_count)
        else:
            fallback = self.directory / "initial_accepted_pairs.csv"
            saved = read_csv(fallback)[1] if fallback.exists() else []
            candidates = [r for r in saved if r["patient_id"] == "C002"] or rows
            candidates = [r for r in candidates if r["patient_id"] == "C002"]
            if not candidates:
                self.update("blocked", reason="No three accepted patients and no existing reviewed C002 fallback; see acquisition/pair_screen logs")
                return
            fields = list(candidates[0])
            for row in candidates:
                row["split"] = "train"
            write_csv(manifest, fields, candidates)
            self.update("running", mode="fallback_smoke_no_validation", reason="Fewer than three accepted patients; original C002 pilot only, capped at 30 total epochs")
        return self.train(manifest, smoke)

    def train(self, manifest, smoke):
        args, work = self.args, self.args.work_dir
        self.status["manifest"] = str(manifest)
        training_deadline = args.stop_at-600
        gpu = None
        while time.time() < training_deadline and not self.stop_requested:
            gpu = idle_gpu(args.gpu)
            if gpu is not None:
                break
            self.update("waiting_for_idle_gpu", phase="training")
            time.sleep(min(30, max(0, training_deadline-time.time())))
        if gpu is None or self.stop_requested:
            self.update("stopped", reason="No idle permitted GPU before training deadline, or stop requested")
            return
        self.env["CUDA_VISIBLE_DEVICES"] = gpu
        model_dir = self.directory / "model"
        model_dir.mkdir(exist_ok=True)
        command = self.command("train_ldct_denoising.py", "--manifest", manifest, "--output", model_dir,
            "--epochs", 30 if smoke else args.epochs, "--steps", 100 if smoke else args.steps,
            "--lr", args.lr, "--patch", *args.patch, "--patches-per-pair", args.patches_per_pair,
            "--stop-at", training_deadline)
        if smoke:
            command += ["--smoke-test"]
            old = work / "runs/denoising_smoke/latest.pth"
            if old.exists():
                import hashlib
                import torch
                from train_ldct_denoising import read_pairs
                normalized, _ = read_pairs(manifest, smoke=True)
                fingerprint = hashlib.sha256(json.dumps(sorted(normalized, key=lambda r: (r.get("low_uid", ""), r["low_image"])), sort_keys=True).encode()).hexdigest()
                prior = torch.load(old, map_location="cpu", weights_only=True)
                compatible = prior.get("smoke_test") is True and prior.get("epoch", 30) < 30 and prior.get("manifest_fingerprint") in (None, fingerprint)
                if compatible:
                    shutil.copy2(old, model_dir / "latest.pth")
                    command += ["--resume"]
                else:
                    self.update("running", fallback_initialization="Fresh weights: prior smoke checkpoint incompatible or already at 30 epochs")
        self.status["gpu"] = gpu
        trained = self.step("training", command, min(args.stop_at-300, training_deadline+120))
        if (not trained and not self.stop_requested and time.time() < training_deadline
                and not self.status["events"][-1].get("signal")):
            retry = [v for v in command if v != "--resume"]
            patch_index = retry.index("--patch")
            retry[patch_index:patch_index+4] = ["--patch", "32", "96", "96"]
            if (model_dir / "latest.pth").exists():
                retry += ["--resume"]
            self.update("running", training_retry="Smaller patches after first training failure; see training.log")
            trained = self.step("training_retry", retry, min(args.stop_at-300, training_deadline+120))
        best = model_dir / "best.pth"
        checkpoint = best if best.exists() else model_dir / "latest.pth"
        self.status["checkpoint"] = str(checkpoint) if checkpoint.exists() else None
        if not checkpoint.exists():
            trained = False
        self.status["training_failures"] = [e for e in self.status["events"] if e["step"].startswith("training") and e.get("returncode") != 0]
        if not trained and self.status["training_failures"]:
            failed = self.status["training_failures"][-1]
            self.status["error"] = f'Training exit {failed.get("returncode")} ({failed.get("signal", "no signal")}), timeout={failed.get("timed_out")}; log={failed.get("log_path")}'
        metrics_path = model_dir / "metrics.jsonl"
        if metrics_path.exists():
            records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            self.status["training_epochs_logged"] = len(records)
            self.status["last_training_metrics"] = records[-1] if records else None
        if checkpoint.exists() and trained and not self.stop_requested and time.time() < args.stop_at:
            fields, run_rows = read_csv(manifest)
            selected = next((r for r in run_rows if r["split"] == "val"), run_rows[0])
            predictions = self.directory / "predictions"
            self.step("inference", self.command("infer_ldct_denoising.py", "--work-dir", work, "--manifest", manifest,
                "--checkpoint", checkpoint, "--low-uid", selected["low_uid"], "--output", predictions), args.stop_at)
            if (predictions / "metrics.json").exists():
                self.status["case_metrics"] = json.loads((predictions / "metrics.json").read_text())
                self.status["comparison_png"] = str(predictions / "comparison.png")
        interrupted = any(e.get("signal") for e in self.status["events"] if e["step"].startswith("training"))
        self.update("stopped" if self.stop_requested else "training_interrupted" if interrupted
                    else "finished" if trained else "training_failed",
                    note="Inspect mode, validation split, screening reports, checkpoints and case metrics. Completion is not a quality guarantee.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("~/raid/Clara/ldct_work"))
    parser.add_argument("--local-root", type=Path, default=Path("~/raid/Clara/ldct_local"))
    parser.add_argument("--source", default="clara_drive:LDCT_and_Projection_Data_Chest/DICOM_NBIA",
                        help="Rclone remote or absolute path to the existing Drive mount")
    parser.add_argument("--patients", type=int, default=20)
    parser.add_argument("--acquisition-hours", type=float, default=2)
    parser.add_argument("--until", help="ISO timestamp with timezone; default next 08:00 Asia/Jakarta")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--existing-manifest", type=Path, help="Train from an existing frozen split; skip all data acquisition/preparation")
    parser.add_argument("--hours", type=float, help="Runtime limit from launch, instead of --until or next morning")
    parser.add_argument("--epochs", type=int, default=100000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patch", type=int, nargs=3, default=[64, 128, 128], metavar=("Z", "Y", "X"))
    parser.add_argument("--patches-per-pair", type=int, default=8)
    args = parser.parse_args()
    for key in ("run_dir", "work_dir", "local_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if (args.patients < 3 or args.acquisition_hours <= 0 or args.epochs < 1 or args.steps < 1
            or args.lr <= 0 or min(args.patch) < 4 or args.patches_per_pair < 1):
        parser.error("patients >=3, positive training settings, and patch dimensions >=4 required")
    if args.hours is not None and (args.until or args.hours < 0.5):
        parser.error("Use --hours >=0.5 without --until")
    if args.existing_manifest:
        args.existing_manifest = args.existing_manifest.expanduser().resolve(strict=True)
        args.patients = len({r["patient_id"] for r in read_csv(args.existing_manifest)[1]})
    target = datetime.now(WIB)+timedelta(hours=args.hours) if args.hours is not None else datetime.fromisoformat(args.until) if args.until else next_morning()
    if target.tzinfo is None:
        parser.error("--until must include a timezone, e.g. +07:00")
    args.stop_at = target.timestamp()
    if args.stop_at-time.time() < 1800:
        parser.error("Need at least 30 minutes before --until")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.local_root.mkdir(parents=True, exist_ok=True)
    lock = (args.work_dir / "overnight.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another overnight runner is active; inspect overnight_latest/status.json")
    runner = NightRun(args)
    signal.signal(signal.SIGTERM, runner.stop)
    signal.signal(signal.SIGINT, runner.stop)
    (args.run_dir / "runner.pid").write_text(str(os.getpid()))
    runner.update("starting", config={**vars(args), "python": sys.executable})
    try:
        runner.pipeline()
    except Exception as error:
        runner.update("failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (args.run_dir / "morning_report.json").write_text(json.dumps(runner.status, indent=2, default=str))


if __name__ == "__main__":
    main()

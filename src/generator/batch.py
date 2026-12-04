"""Generate a training pool on CPU. Run worldleague generate --help."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import filecmp
import fcntl
import json
import os
import time

import numpy as np
import yaml

from common.io import write_json
from .scene_release import SceneSampler
from .templates import read_data, release_path


YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def write_document(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        if path.suffix == ".yaml":
            yaml.dump(value, handle, Dumper=YAML_DUMPER, sort_keys=False, allow_unicode=True, width=110)
        else:
            json.dump(value, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def publish_catalogue(pool, staging, protocol, additions):
    path = pool / "catalogue.json"
    with (pool / ".catalogue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalogue = json.loads(path.read_text()) if path.exists() else {"instruction_protocol": protocol, "tasks": []}
        rows = {row["alias"]: row for row in catalogue["tasks"]}
        for row in additions:
            alias = row["alias"]
            if alias in rows and rows[alias] != row:
                raise FileExistsError(f"Conflicting catalogue entry {alias} in {pool}. Use a different seed or pool.")
            rows[alias] = row

        # Validate the whole batch before exposing any files. Identical retries
        # can also finish a publication interrupted before its catalogue update.
        missing = []
        for source in staging.rglob("*"):
            if source.is_file():
                dest = pool / source.relative_to(staging)
                if not dest.exists():
                    missing.append((source, dest))
                elif not filecmp.cmp(source, dest, shallow=False):
                    raise FileExistsError(f"Conflicting instance file {dest}. Use a different seed or pool.")
        for source, dest in missing:
            dest.parent.mkdir(parents=True, exist_ok=True)
            source.chmod(0o600)
            os.link(source, dest)
        if not path.exists() or len(rows) != len(catalogue["tasks"]):
            catalogue["tasks"] = list(rows.values())
            write_json(path, catalogue)


def generate(template, benchmark, pool, seed, count, candidate_budget=None):
    start = time.monotonic()
    if pool.resolve() == benchmark.resolve():
        raise ValueError("Select a separate destination for the training pool.")
    path = release_path(template)
    sampler = SceneSampler(read_data(path), path.parent, seed)
    spec = sampler.spec
    pool.mkdir(parents=True, exist_ok=True)
    attempts = 0
    failures = Counter()
    accepted = []
    with TemporaryDirectory(dir=pool, prefix=".batch-") as directory:
        staging = Path(directory)
        while sampler.schedule and len(accepted) < count and (candidate_budget is None or attempts < candidate_budget):
            index = attempts
            attempts += 1
            child_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
            alias = f'{spec["id"]}-s{seed}-i{index}'
            base, choice, params, failure = sampler.draw(np.random.default_rng(child_seed), alias)
            if failure is not None:
                failures[failure] += 1
                continue
            task, scene = base["task"], base["scene"]
            task["defaults"]["seed"] = child_seed
            row = {**base["row"], "template_id": spec["id"], "layout": choice["scene"], "branch": choice["branch"]}
            record = {"alias": alias, "template_id": spec["id"], "batch_seed": seed, "candidate_index": index,
                      "seed": child_seed, "parameters": params, "reference_trajectory": {
                          "status": "unverified", "steps": sampler.module.example(spec, choice, params)}}
            write_document(staging / row["task_file"], task)
            write_document(staging / row["scene_file"], scene)
            write_document(staging / "sources/json_clean" / scene["source"]["json"], base["source"])
            write_document(staging / "records" / (alias + ".json"), record)
            accepted.append(row)
        publish_catalogue(pool, staging, "task_instructions_v3", accepted)
    elapsed = time.monotonic() - start
    metrics = {"template": spec["id"], "batch_seed": seed, "requested": count,
               "candidate_budget": candidate_budget, "attempts": attempts, "accepted": len(accepted),
               "predicate_failures": dict(failures), "interruptions": 0, "elapsed_s": elapsed,
               "seconds_per_accepted": elapsed / len(accepted) if accepted else None,
               "accepted_per_second": len(accepted) / elapsed if elapsed else None,
               "layouts": dict(Counter(r["layout"] for r in accepted)),
               "branches": dict(Counter(r["branch"] for r in accepted)),
               "unrepresented_branches": sampler.release_missing}
    if not sampler.schedule:
        metrics["reason"] = "No choices remained at template construction."
    write_json(pool / "logs" / f'{spec["id"]}-s{seed}-{time.time_ns()}.json', metrics)
    return metrics

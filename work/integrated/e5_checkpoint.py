"""Read verified E5 prefixes and restore cases without modifying prior evidence."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat

DATABASES = ("client.sqlite", "provider.sqlite")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(1024*1024),b""):
            digest.update(data)
    return digest.hexdigest()


def contents_sha(directory):
    contents={}
    for path in sorted(directory.rglob("*")):
        info=path.lstat()
        if stat.S_ISREG(info.st_mode):
            contents[path.relative_to(directory).as_posix()]=[info.st_size,sha(path)]
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError("Unexpected object in E5 archive")
    return hashlib.sha256(json.dumps(contents,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def prefix(record_path, schedule, manifest, predecessor):
    record_path=record_path.resolve(strict=True)
    if record_path.is_dir():
        eligible=[]
        for p in record_path.glob("*.json"):
            if p.name.endswith(".intent.json"):
                continue
            record=read(p)
            n=((record.get("original") or {}).get("ledger") or {}).get("done",0)
            if record.get("state")=="archived" and n:
                eligible.append((n,record["proof"]["finished_at"],p))
        if not eligible:
            raise ValueError("No verified E5 prefix is available")
        # Choose one attempt. Never combine competing rows or choose by their timing.
        record_path=max(eligible)[2]
    record=read(record_path)
    ledger=record.get("original") or {}
    proof=record["proof"]
    archive=Path(record["archive"])
    attempt=proof["attempt_id"]
    if (record["job"]!="G1-E5-restart" or record["state"]!="archived" or
            archive.name!=attempt or record_path.name!=attempt+".json" or
            record_path.parts[-4:-1]!=("g1-g4-limited","reconciled","G1-E5-restart") or
            archive.resolve(strict=True)!=archive or (archive/"COMPLETE.json").exists()):
        raise ValueError("Expected a reconciled, unsealed E5 attempt")
    state=record_path.parents[3]
    for relative, field in (
            (f"receipts/{attempt}.json","receipt_sha256"),
            (f"guardians/{attempt}.json","guardian_sha256"),
            (f"logs/{attempt}.telemetry.jsonl","telemetry_sha256")):
        if sha(state/relative)!=proof[field]:
            raise ValueError("Interruption evidence changed")
    if ledger.get("tree_sha256")!=contents_sha(archive):
        raise ValueError("E5 archive changed since reconciliation")
    origin=read(archive/"manifest.json")
    comparable=json.loads(json.dumps(manifest))
    if any(origin[k]!=comparable[k] for k in ("track","options","native_sources","allocation","expected_scheduled",
                                               "hardware","cpu","threads","python","sqlite")):
        raise ValueError("E5 archive design or timing environment differs")
    current=manifest["source_sha256"]
    previous=origin["source_sha256"]
    if current != previous and (origin["head"], previous) not in (predecessor or ()):
        raise ValueError("E5 archive source does not match this execution's declared lineage. Use the matching research checkout for historical recovery.")
    with closing(sqlite3.connect((archive/"schedule.sqlite").as_uri()+"?mode=ro",uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchall()!=[("ok",)]:
            raise ValueError("E5 archive ledger is invalid")
        rows=db.execute("SELECT id,plan,status,result FROM jobs ORDER BY rowid").fetchall()
    reused={}
    pending=False
    for (ident, job),(saved_ident,plan,status,result) in zip(schedule,rows,strict=True):
        if (saved_ident,json.loads(plan))!=(ident,job):
            raise ValueError("E5 schedule differs from archived plan")
        if status!="done":
            if status not in ("not_run","started") or result is not None:
                raise ValueError("E5 archive contains unverified outcomes")
            pending=True
            continue
        if pending or result is None:
            raise ValueError("E5 completed cases are not an ordered prefix")
        raw=archive/ident
        if not raw.is_dir() or {p.name for p in raw.iterdir()}!=set(DATABASES):
            raise ValueError("Incomplete raw E5 case "+ident)
        reused[ident]=json.loads(result)
    if len(reused)!=ledger["ledger"].get("done",0):
        raise ValueError("E5 prefix count differs from reconciled archive")
    return archive,reused,dict(attempt_id=attempt,archive_tree_sha256=ledger["tree_sha256"],
                               checkpoint_record_sha256=sha(record_path),source_head=origin["head"],
                               native_timing_source="original attempted execution",
                               reused=len(reused),new=len(schedule)-len(reused))


def restore(archive,destination):
    destination.mkdir()
    for name in DATABASES:
        shutil.copyfile(archive/name,destination/name)
        with (destination/name).open("rb") as stream:
            os.fsync(stream.fileno())
    for path in (destination,destination.parent):
        fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def case_bytes(directory):
    if set(p.name for p in directory.iterdir()) != set(DATABASES):
        raise ValueError("Unexpected or missing E5 database in " + str(directory))
    hashes = {}
    for name in DATABASES:
        path = directory / name
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("Expected a regular SQLite database")
        hashes[name] = sha(path)
    return hashes


def checked_case(folder, job, expected_proof=None):
    record_path = folder / "result.json"
    if expected_proof is not None and sha(record_path) != expected_proof:
        raise ValueError("Changed durable E5 receipt")
    record = read(record_path)
    if record["job"] != job or record["raw"] != case_bytes(folder / "raw"):
        raise ValueError("Durable E5 key or database digest mismatch")
    result = record["result"]
    if (result["profile"], result["arm"], result["fault"], result["window"], result["tie"]) != (
            job["profile"], job["arm"], job["fault"], job["lag"], job["tie"]):
        raise ValueError("Durable E5 result identity mismatch")
    return record


def durable_cases(cache, output, schedule, binding, archive, reused, trial, hook=lambda phase, key: None):
    """Own a stable per-revision store. Publish both files and their result before committing a key."""
    import fcntl
    import tempfile
    from time import perf_counter_ns

    cache.mkdir(exist_ok=True)
    sync_dir(cache.parent)
    with (cache / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases = cache / "cases"
        work = cache / "staging"
        cases.mkdir(exist_ok=True)
        work.mkdir(exist_ok=True)
        with closing(sqlite3.connect(cache / "schedule.sqlite")) as db:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS identity(binding TEXT NOT NULL)")
                identity = json.dumps(binding, sort_keys=True)
                observed = db.execute("SELECT binding FROM identity").fetchall()
                if not observed:
                    db.execute("INSERT INTO identity VALUES(?)", (identity,))
                    db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,plan TEXT NOT NULL,status TEXT NOT NULL,result TEXT)")
                    db.execute("CREATE TABLE receipts(id TEXT PRIMARY KEY,sha256 TEXT NOT NULL)")
                    db.executemany("INSERT INTO jobs VALUES(?,?,'not_run',NULL)",
                                   [(key, json.dumps(job)) for key, job in schedule])
                elif observed != [(identity,)]:
                    raise ValueError("E5 checkpoint belongs to a different execution")
            sync_dir(cache)
            rows = db.execute("SELECT j.id,plan,status,result,r.sha256 FROM jobs j LEFT JOIN receipts r ON j.id=r.id ORDER BY j.rowid").fetchall()
            pending = False
            for (key, job), (ident, plan, status, result, proof) in zip(schedule, rows, strict=True):
                if key != ident or json.loads(plan) != job:
                    raise ValueError("E5 resume schedule changed")
                if status == "done":
                    if pending or not proof or not result:
                        raise ValueError("E5 committed rows must form a contiguous prefix")
                elif status in ("started", "not_run") and proof is None and result is None:
                    pending = True
                else:
                    raise ValueError("Unexpected E5 checkpoint status")
            stats = dict(already_committed=0, adopted_directory=0, restored=0, computed=0,
                         verify_ns=0, restore_ns=0, compute_ns=0, commit_ns=0, export_ns=0)
            for (key, job), (_, _, status, prior, proof) in zip(schedule, rows, strict=True):
                folder = cases / key
                start = perf_counter_ns()
                if status == "done":
                    record = checked_case(folder, job, proof)
                    if record["result"] != json.loads(prior):
                        raise ValueError("E5 directory and ledger disagree")
                    stats["verify_ns"] += perf_counter_ns() - start
                    stats["already_committed"] += 1
                    continue
                with db:
                    db.execute("UPDATE jobs SET status='started' WHERE id=?", (key,))
                if not folder.exists():
                    ready = [p for p in work.glob(key + ".*") if (p / "result.json").exists()]
                    if len(ready) > 1:
                        raise ValueError("Competing completed E5 directories")
                    if ready:
                        staged = ready[0]
                        checked_case(staged, job)
                    else:
                        staged = Path(tempfile.mkdtemp(dir=work, prefix=key + "."))
                        raw = staged / "raw"
                        measured = perf_counter_ns()
                        if key in reused:
                            restore(archive / key, raw)
                            result = reused[key]
                            action = "restore"
                        else:
                            result = trial(raw, **{k: v for k, v in job.items() if k != "key"})
                            action = "compute"
                        elapsed = perf_counter_ns() - measured
                        stats[action + "_ns"] += elapsed
                        stats["restored" if action == "restore" else "computed"] += 1
                        raw_hashes = case_bytes(raw)
                        if key in reused and raw_hashes != case_bytes(archive / key):
                            raise ValueError("Archive copy differs")
                        for name in DATABASES:
                            with (raw / name).open("rb") as stream:
                                os.fsync(stream.fileno())
                        sync_dir(raw)
                        with (staged / "result.tmp").open("x") as stream:
                            json.dump(dict(job=job, raw=raw_hashes, result=result, phase=action,
                                           execution_ns=elapsed), stream, sort_keys=True, allow_nan=False)
                            stream.flush()
                            os.fsync(stream.fileno())
                        (staged / "result.tmp").rename(staged / "result.json")
                        sync_dir(staged)
                        sync_dir(work)
                    staged.rename(folder)
                    sync_dir(cases)
                    sync_dir(work)
                else:
                    stats["adopted_directory"] += 1
                record = checked_case(folder, job)
                if key in reused and (record["result"] != reused[key] or record["raw"] != case_bytes(archive / key)):
                    raise ValueError("Recovered directory differs from original E5 evidence")
                hook("before_commit", key)
                start = perf_counter_ns()
                with db:
                    db.execute("UPDATE jobs SET status='done',result=? WHERE id=?",
                               (json.dumps(record["result"]), key))
                    db.execute("INSERT INTO receipts VALUES(?,?)", (key, sha(folder / "result.json")))
                stats["commit_ns"] += perf_counter_ns() - start
                hook("after_commit", key)
            start = perf_counter_ns()
            for key, _ in schedule:
                restore(cases / key / "raw", output / key)
                if case_bytes(output / key) != read(cases / key / "result.json")["raw"]:
                    raise ValueError("Final E5 export differs")
            target = output / "schedule.sqlite"
            with target.open("xb"):
                pass
            with closing(sqlite3.connect(target)) as final:
                db.backup(final)
            stats["export_ns"] = perf_counter_ns() - start
            return [json.loads(r[0]) for r in db.execute("SELECT result FROM jobs ORDER BY rowid")], stats

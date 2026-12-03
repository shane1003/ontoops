"""Runs the experiment queue in the background and resumes after a stop.

Runs from experiment/: queue.tsv paths, runs/ and pdfs/ resolve there, .env stays in run/:

    mkdir -p runs && setsid nohup uv run --python 3.12 --env-file ../run/.env \
        --with 'psycopg[binary]>=3.2' python run_queue.py > runs/queue.log 2>&1 &

    python3 run_queue.py --status    # progress
    touch runs/STOP                  # stop after the current stage

The service code and run_document.py stay unchanged: this module imports their functions and
only adds the queue, the state file, the environment record and the progress log.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The experiment's own stack (compose.yml).
PROJECT = "ontoops-v15-exp"
sys.path.insert(0, str(ROOT / "run" / "native"))

import document_dump  # noqa: E402
import run_document  # noqa: E402
from run_document import CQ, PATHS, STAGES, VERIFY, RunError  # noqa: E402

QUEUE = Path(__file__).with_name("queue.tsv")
CHECKPOINT = "CHECKPOINT"
INDEX_FIELDS = (
    "slug",
    "run",
    "document_id",
    "status",
    "started",
    "finished",
    "commit",
    "env_drift",
)
# A stage running longer than this gets a "still running" line, then again every period.
HEARTBEAT_SECONDS = 3600
# A service log line can quote model output (a runaway's tail); reasons are cut before it.
REASON_LIMIT = 80
REQUEST_TIMEOUT_SECONDS = 10
COMMAND_TIMEOUT_SECONDS = 30


class Stopped(Exception):
    pass


@dataclass(frozen=True)
class Entry:
    slug: str
    run: int
    pdf: Path

    @property
    def key(self) -> str:
        return f"{self.slug}-r{self.run}"

    @property
    def base_iri(self) -> str:
        return f"http://ontoops.local/{self.slug}/r{self.run}/"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_queue(path: Path) -> list[Entry | str]:
    """Reads `slug run pdf` lines and CHECKPOINT lines; # starts a comment."""
    items: list[Entry | str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if fields == [CHECKPOINT]:
            items.append(CHECKPOINT)
        else:
            slug, run, pdf = fields
            items.append(Entry(slug, int(run), Path(pdf)))
    return items


def load_index(runs: Path) -> dict[str, dict[str, str]]:
    path = runs / "index.tsv"
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    rows = [dict(zip(INDEX_FIELDS, line.split("\t"), strict=True)) for line in lines if line]
    return {f"{row['slug']}-r{row['run']}": row for row in rows}


def save_index(runs: Path, rows: dict[str, dict[str, str]]) -> None:
    """Rewrites the whole state file through a rename, so a crash never leaves half a file."""
    lines = ["\t".join(INDEX_FIELDS)]
    lines += ["\t".join(row.get(field, "") for field in INDEX_FIELDS) for row in rows.values()]
    temporary = runs / "index.tsv.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(runs / "index.tsv")


class Progress:
    """Prints every progress message with its time and the run it belongs to."""

    def send(self, text: str, thread: str = "queue") -> None:
        print(f"{now()} [{thread}] {text}", flush=True)


class Heartbeat:
    """Prints a line for every full period the current stage has been running."""

    def __init__(self, progress: Progress, period: float = HEARTBEAT_SECONDS) -> None:
        self.progress = progress
        self.period = period
        self.current: tuple[str, str, float] | None = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def watch(self, thread: str, stage: str) -> None:
        self.current = (thread, stage, time.monotonic())

    def clear(self) -> None:
        self.current = None

    def loop(self) -> None:
        reported: tuple[str, str, float] | None = None
        periods = 0
        while not self.stopped.wait(min(60.0, self.period)):
            current = self.current
            if current is None:
                continue
            if current != reported:
                reported, periods = current, 0
            thread, stage, started = current
            if (time.monotonic() - started) >= self.period * (periods + 1):
                periods += 1
                hours = self.period * periods / 3600
                self.progress.send(f"⏳ {stage} 진행 중 ({hours:g}시간 경과)", thread)

    def stop(self) -> None:
        self.stopped.set()


def command(arguments: list[str], *, merged: bool = False) -> str:
    """stdout of a read-only command; merged adds stderr, where docker logs puts a service's."""
    try:
        completed = subprocess.run(  # noqa: S603
            arguments,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merged else subprocess.PIPE,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"error: {error}"
    return completed.stdout.strip()


def containers() -> dict[str, dict[str, str]] | str:
    """Image id and start time of each container of the experiment stack, read-only."""
    ids = command(["docker", "compose", "-p", PROJECT, "ps", "-q"])
    if ids.startswith("error:") or not ids:
        return ids or "error: no running Compose container"
    template = "{{.Name}}\t{{.Config.Image}}\t{{.Image}}\t{{.State.StartedAt}}"
    output = command(["docker", "inspect", "--format", template, *ids.split()])
    if output.startswith("error:"):
        return output
    found = {}
    for line in output.splitlines():
        name, image, image_id, started_at = line.split("\t")
        found[name.lstrip("/")] = {"image": image, "image_id": image_id, "started_at": started_at}
    return found


def models() -> list[str] | str:
    """Model ids of the LiteLLM endpoint when run/.env names it; never fails the run."""
    base = os.environ.get("LLM_BASE_URL", "")
    if not base:
        return "skipped: LLM_BASE_URL is not set in run/.env"
    request = urllib.request.Request(f"{base.rstrip('/')}/models")
    if key := os.environ.get("LLM_API_KEY"):
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return [model["id"] for model in json.loads(response.read())["data"]]
    except (OSError, ValueError, KeyError) as error:
        return f"error: {error}"


def environment() -> dict[str, object]:
    status = command(["git", "-C", str(ROOT), "status", "--porcelain"])
    return {
        "recorded_at": now(),
        "commit": command(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "dirty_paths": status.splitlines(),
        "containers": containers(),
        "models": models(),
    }


def drift(start: dict[str, object], end: dict[str, object]) -> list[str]:
    """Names what changed between two environment records, ignoring the record time."""
    return [key for key in ("commit", "containers", "models") if start[key] != end[key]]


def resume_index(runs: Path, document_id: str) -> int:
    """Index of the first stage without a successful answer in the document's stage log.

    A tbox-verify answer counts only when it passed, as run_document.run stops otherwise.
    """
    done = set()
    log = runs / f"{document_id}.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if not 200 <= record["status"] < 300:  # noqa: PLR2004
                continue
            if record["stage"] == VERIFY and json.loads(record["body"]).get("passed") is not True:
                continue
            done.add(record["stage"])
    return next((index for index, path in enumerate(PATHS) if path not in done), len(PATHS))


def summary(answer: dict[str, object]) -> str:
    """The counts and flags of a stage answer, e.g. `paragraphs=241 drafts=2194`."""
    parts = []
    for key, value in answer.items():
        if key == "document_id":
            continue
        if isinstance(value, list):
            parts.append(f"{key}={len(value)}")
        elif isinstance(value, dict):
            parts.append(f"{key}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}")
        else:
            parts.append(f"{key}={value}")
    return " ".join(parts)


class Runner:
    def __init__(self, options: argparse.Namespace, progress: Progress) -> None:
        self.options = options
        self.progress = progress
        self.runs: Path = run_document.RUNS_DIR
        # One log tag per queue start and per run.
        self.queue_thread = f"queue-{datetime.now():%Y%m%d-%H%M%S}"
        self.thread = self.queue_thread
        self.stage: tuple[str, str] | None = None
        self.stage_started = ""
        self.heartbeat = Heartbeat(progress, options.heartbeat_seconds)
        self.original_log = run_document.log
        run_document.log = self.log  # observe every stage attempt, including retries

    def close(self) -> None:
        run_document.log = self.original_log
        self.heartbeat.stop()

    def log(self, args: argparse.Namespace, record: dict[str, object]) -> None:
        self.original_log(args, record)
        status, attempt = int(record["status"]), int(record["attempt"])
        # call_stage retries only a call that got no HTTP answer (status 0); any status ends it.
        if status == 0 and attempt <= run_document.RETRIES:
            self.progress.send(
                f"⟳ {record['stage']} 재시도 {attempt}/{run_document.RETRIES} (HTTP {status})",
                self.thread,
            )

    def check_stop(self) -> None:
        stop = self.runs / "STOP"
        if stop.exists():
            stop.unlink()
            raise Stopped

    def run_entry(self, entry: Entry, rows: dict[str, dict[str, str]]) -> None:
        # Until the run has a document, anything it reports carries the queue's tag.
        self.thread = self.queue_thread
        row = rows.setdefault(
            entry.key, {"slug": entry.slug, "run": str(entry.run), "status": "pending"}
        )
        args = argparse.Namespace(
            pdf=entry.pdf,
            name=entry.key,
            cq_url=self.options.cq_url,
            ontoagent_url=self.options.ontoagent_url,
            base_iri=entry.base_iri,
            document_id=row.get("document_id") or None,
        )
        env_start = environment()
        if args.document_id is None:
            self.check_stop()
            args.document_id = run_document.register(args)
            # Registration is not idempotent: record the id before anything else can fail.
            row.update(document_id=args.document_id, started=now())
            first = 0
            self.thread = run_thread(entry, args.document_id)
            self.progress.send(f"▶ {entry.key} 시작 · doc {args.document_id}", self.thread)
        else:
            self.thread = run_thread(entry, args.document_id)
            first = resume_index(self.runs, args.document_id)
            stage = PATHS[first] if first < len(PATHS) else "dump"
            self.progress.send(
                f"↻ {entry.key} 재개 @ {stage} · doc {args.document_id}", self.thread
            )
        row.update(status="running", commit=str(env_start["commit"])[:12])
        save_index(self.runs, rows)
        record = self.runs / args.document_id / "env.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"start": env_start}, indent=2, ensure_ascii=False) + "\n")
        self.run_stages(args, first)
        destination = document_dump.dump_document(
            args.document_id, self.options.database_url, self.runs
        )
        env_end = environment()
        changed = drift(env_start, env_end)
        record.write_text(
            json.dumps(
                {"start": env_start, "end": env_end, "drift": changed}, indent=2, ensure_ascii=False
            )
            + "\n"
        )
        row.update(status="done", finished=now(), env_drift=",".join(changed) or "none")
        save_index(self.runs, rows)
        if changed:
            self.progress.send(
                f"⚠ {entry.key} 실행 중 환경 변경: {', '.join(changed)}", self.thread
            )
        self.progress.send(f"✅ {entry.key} 완료 · 산출물 {destination}", self.thread)

    def run_stages(self, args: argparse.Namespace, first: int) -> None:
        for number, stage in enumerate(STAGES[first:], start=first + 1):
            self.check_stop()
            path = stage[1]
            self.stage, self.stage_started = stage, now()
            self.heartbeat.watch(self.thread, path)
            started = time.monotonic()
            answer = run_document.call_stage(args, stage)
            self.heartbeat.clear()
            seconds = round(time.monotonic() - started, 1)
            self.progress.send(
                f"✓ [{number}/{len(STAGES)}] {path} {seconds}s {summary(answer)}", self.thread
            )
            if path == VERIFY and answer.get("passed") is not True:
                raise RunError(f"{VERIFY}: passed is not true, not promoting")


def preflight(options: argparse.Namespace) -> None:
    """Fails before any model call when the database or a service does not answer."""
    document_dump.check_database(options.database_url)
    for base in (options.cq_url, options.ontoagent_url):
        parts = urllib.parse.urlsplit(base)
        health = f"{parts.scheme}://{parts.netloc}/health"
        try:
            with urllib.request.urlopen(health, timeout=REQUEST_TIMEOUT_SECONDS):
                pass
        except OSError as error:
            raise ValueError(f"{health} did not answer: {error}") from error


def run_thread(entry: Entry, document_id: str) -> str:
    """The log tag of one run: a resumed run keeps its document, so its tag too."""
    return f"{entry.key}-{document_id[:8]}"


def container_of(stage: tuple[str, str]) -> str:
    service = "cq-generation" if stage[0] == CQ else "ontoagent"
    return f"{PROJECT}-{service}-1"


def service_log(container: str, since: str) -> dict[str, object]:
    """The last traceback and the per-unit failures a service logged since the stage started.

    Only exception names, source locations and shortened reasons are kept, never quoted text.
    """
    output = command(["docker", "logs", "--since", since, container], merged=True)
    if output.startswith("error:"):
        return {"error": output}
    lines = output.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("Traceback")]
    frames: list[str] = []
    exception = ""
    if starts:
        block = lines[starts[-1] + 1 :]
        for index, line in enumerate(block):
            if match := re.search(r'File "/srv/[^"]+/src/([^"]+)", line (\d+), in (\S+)', line):
                frames.append(f"{match[1]}:{match[2]} {match[3]}")
            elif line and not line.startswith(" "):
                exception = line[:200]
                del block[index:]
                break
    units: dict[str, list[str]] = {}
    for line in lines:
        if match := re.search(r"^(\S+): unit (.+?) failed: (.+)$", line):
            reason = re.split(r"[;:]\s", match[3], maxsplit=1)[0][:REASON_LIMIT]
            units.setdefault(f"{match[1]}: {reason}", []).append(match[2])
    return {"exception": exception, "frames": frames[-8:], "units": units}


def paragraph_places(database_url: str, ids: list[str]) -> dict[str, str]:
    """seq/total, pages and the nearest heading of each paragraph id; text is never read."""
    uuids = [unit for unit in ids if re.fullmatch(r"[0-9a-f-]{36}", unit)]
    if not uuids:
        return {}
    query = """
        SELECT p.paragraph_id::text, p.seq,
               (SELECT count(*) FROM paragraph q WHERE q.document_id = p.document_id),
               p.pages, p.heading_path[array_length(p.heading_path, 1)]
        FROM paragraph p WHERE p.paragraph_id = ANY(%s::uuid[])"""
    with document_dump.database_connection(database_url) as connection:
        rows = connection.execute(query, (uuids,)).fetchall()
    return {
        row[0]: f"seq {row[1]}/{row[2]}, p.{','.join(map(str, row[3]))}, 절 {row[4] or '-'}"
        for row in rows
    }


def vllm_load(runs: Path, since: str) -> str:
    """Peak load in runs/vllm_load.tsv since the stage started, when the sampler ran."""
    path = runs / "vllm_load.tsv"
    if not path.exists():
        return "기록 없음 (runs/vllm_load.tsv)"
    start = datetime.fromisoformat(since).astimezone().replace(tzinfo=None)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) == 5 and datetime.fromisoformat(fields[0]) >= start:  # noqa: PLR2004
            rows.append(fields)
    if not rows:
        return "단계 구간의 샘플 없음"
    running = max(int(row[1]) for row in rows)
    waiting = max(int(row[2]) for row in rows)
    preempted = int(rows[-1][3]) - int(rows[0][3])
    kv = max(float(row[4]) for row in rows)
    return f"처리 중 최대 {running}, 대기 최대 {waiting}, preemption {preempted}, KV 최대 {kv:.2f}"


def failure_report(runner: Runner, entry: Entry, row: dict[str, str], error: Exception) -> str:
    """An issue-shaped account of a stop, printed and saved beside its dump.

    Every part is best effort: a part that cannot be read says so, and the report is still written.
    """
    document = row.get("document_id") or ""
    stage = runner.stage
    path = stage[1] if stage else "(단계 전)"
    lines = [
        f"🚨 실패 리포트: {entry.key} {path} 실패, 큐 전체 정지",
        "",
        "요약",
        f"{entry.key}의 {path}가 실패해 큐 전체가 멈췄다.",
        f"오류: {str(error)[:300]}",
        "",
        "발생 환경",
        f"- 실행: {entry.key} · doc {document or '(미등록)'} · {entry.pdf} · {entry.base_iri}",
        f"- 단계 시작: {runner.stage_started or '-'} · 실패: {now()}",
    ]
    try:
        env = json.loads((runner.runs / document / "env.json").read_text())["start"]
        dirty = env["dirty_paths"]
        lines.append(f"- 커밋: {str(env['commit'])[:12]} (미커밋 {len(dirty)}개)")
        if isinstance(env["containers"], dict):
            images = ", ".join(
                f"{value['image']} {value['image_id'][7:19]}"
                for name, value in sorted(env["containers"].items())
                if name.endswith(("cq-generation-1", "ontoagent-1"))
            )
            lines.append(f"- 서비스 이미지: {images}")
    except (OSError, ValueError, KeyError, TypeError):
        lines.append("- 커밋·이미지: env.json을 읽지 못함")
    lines += ["", "진행 상황"]
    done = resume_index(runner.runs, document) if document else 0
    lines.append(f"- 성공한 단계: {done}/{len(STAGES)}" + (f" (마지막 {PATHS[done - 1]})" if done else ""))
    if stage and runner.stage_started:
        log = service_log(container_of(stage), runner.stage_started)
        lines += ["", f"실제 사례 (서비스 로그: {container_of(stage)}, 단계 시작 이후)"]
        if "error" in log:
            lines.append(f"- 로그를 읽지 못함: {log['error'][:200]}")
        else:
            lines.append(f"- 예외: {log['exception'] or '없음 (traceback 없음)'}")
            lines += [f"  · {frame}" for frame in log["frames"]]
            units: dict[str, list[str]] = log["units"]  # type: ignore[assignment]
            places: dict[str, str] = {}
            try:
                ids = [unit for found in units.values() for unit in found[:5]]
                places = paragraph_places(runner.options.database_url, ids)
            except (ValueError, OSError):
                pass
            for reason, found in units.items():
                lines.append(f"- 단위 실패 {len(found)}건: {reason}")
                for unit in found[:5]:
                    lines.append(f"  · {unit}" + (f" ({places[unit]})" if unit in places else ""))
        lines += ["", f"vLLM 부하 (단계 동안): {vllm_load(runner.runs, runner.stage_started)}"]
    lines += [
        "",
        "재개",
        "원인을 고친 뒤 래퍼를 다시 띄우면 실패한 단계부터 같은 document_id로 이어서 돈다.",
    ]
    report = "\n".join(lines)
    if document:
        folder = runner.runs / document
        folder.mkdir(parents=True, exist_ok=True)
        name = f"failure-{datetime.now():%Y%m%d-%H%M%S}.md"
        (folder / name).write_text(report + "\n", encoding="utf-8")
    return report


def process_queue(runner: Runner, items: list[Entry | str]) -> int:
    """Runs the entries in order; returns the exit code."""
    rows = load_index(runner.runs)
    remaining = [
        item.key
        for item in items
        if isinstance(item, Entry) and rows.get(item.key, {}).get("status") != "done"
    ]
    runner.progress.send(
        f"🚀 큐 시작 · 남은 실행 {len(remaining)}개: {' '.join(remaining)}", runner.queue_thread
    )
    for item in items:
        if item == CHECKPOINT:
            runner.progress.send(
                "⏸ CHECKPOINT 도달 · 결과 확인 후 queue.tsv에서 줄을 지우고 재시작",
                runner.queue_thread,
            )
            return 0
        assert isinstance(item, Entry)
        if rows.get(item.key, {}).get("status") == "done":
            continue
        runner.stage = None
        try:
            runner.run_entry(item, rows)
        except Stopped:
            rows[item.key]["status"] = "stopped"
            save_index(runner.runs, rows)
            runner.progress.send(f"⏹ STOP 파일로 정지 · {item.key}", runner.thread)
            return 0
        except (RunError, ValueError, OSError) as error:
            row = rows[item.key]
            row.update(status="failed", finished=now())
            save_index(runner.runs, rows)
            try:
                report = failure_report(runner, item, row, error)
            except Exception as broken:  # noqa: BLE001 - the stop line must still be printed
                report = f"❌ {item.key} 실패 · 큐 전체 정지\n{error}\n(리포트 생성 실패: {broken})"
            runner.progress.send(report, runner.thread)
            runner.progress.send(
                f"{report.splitlines()[0]}\n전문: "
                f"runs/{row.get('document_id') or '-'}/failure-*.md",
                runner.queue_thread,
            )
            return 1
    runner.progress.send("🏁 큐 완료", runner.queue_thread)
    return 0


def acquire_lock(runs: Path) -> bool:
    """Refuses a second wrapper: two would register the same document twice."""
    lock = runs / "queue.pid"
    if lock.exists():
        try:
            os.kill(int(lock.read_text().strip()), 0)
        except (OSError, ValueError):
            pass
        else:
            return False
    lock.write_text(f"{os.getpid()}\n")
    return True


def print_status(runs: Path) -> None:
    lock = runs / "queue.pid"
    alive = False
    if lock.exists():
        try:
            os.kill(int(lock.read_text().strip()), 0)
            alive = True
        except (OSError, ValueError):
            pass
    print(f"wrapper: {'running' if alive else 'not running'}")  # noqa: T201
    index = runs / "index.tsv"
    print(index.read_text(encoding="utf-8") if index.exists() else "no index.tsv yet")  # noqa: T201


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--status", action="store_true", help="print progress and exit")
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("--cq-url", default="http://localhost:48774/api/v1")
    parser.add_argument("--ontoagent-url", default="http://localhost:48775/api/v1")
    parser.add_argument("--heartbeat-seconds", type=float, default=HEARTBEAT_SECONDS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    options = parse(argv)
    runs: Path = run_document.RUNS_DIR
    if options.status:
        print_status(runs)
        return 0
    runs.mkdir(parents=True, exist_ok=True)
    if not acquire_lock(runs):
        print("another run_queue.py is running (runs/queue.pid)", file=sys.stderr)  # noqa: T201
        return 1
    progress = Progress()
    # The load sampler feeds the failure report and stops on its own when queue.pid is gone.
    subprocess.Popen(  # noqa: S603
        ["bash", str(Path(__file__).with_name("vllm_load.sh"))],  # noqa: S607
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    runner = None
    try:
        options.database_url = document_dump.database_url()
        preflight(options)
        runner = Runner(options, progress)
        return process_queue(runner, read_queue(options.queue))
    except (ValueError, OSError) as error:
        progress.send(f"❌ 큐 시작 실패: {error}")
        return 1
    except BaseException as error:
        progress.send(f"❌ 래퍼 비정상 종료: {type(error).__name__}: {error}")
        raise
    finally:
        if runner is not None:
            runner.close()
        (runs / "queue.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())

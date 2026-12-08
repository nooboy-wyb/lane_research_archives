"""Timestamp batch directories; preserve caller-specified internal filenames."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re

BEIJING = timezone(timedelta(hours=8), name="UTC+08:00")
SECTIONS = ("code", "images", "review", "metrics", "logs", "records")


def beijing_now():
    return datetime.now(BEIJING)


def _time(value=None):
    value = beijing_now() if value is None else value
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("An explicit timezone is required")
    return value.astimezone(BEIJING)


def _token(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Use letters, digits, underscores or hyphens: " + value)
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GenerationRun:
    """One writer per run; frozen files are exclusive, never overwritten."""

    def __init__(self, root, metadata):
        self.root = Path(root).resolve()
        self.metadata = metadata
        self.run_id = metadata["run_id"]
        self.task = metadata["task"]
        self.manifest = self.path("images.jsonl", section="records")

    @classmethod
    def create(cls, base, task, *, started_at=None):
        task = _token(task)
        moment = _time(started_at)
        base = Path(base).resolve()
        base.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            run_id = f"{moment:%Y%m%d_%H}_{task}_r{number:02d}"
            root = base / run_id
            try:
                root.mkdir()
                break
            except FileExistsError:
                number += 1
        for section in SECTIONS:
            (root / section).mkdir()
        metadata = {
            "naming_protocol": "beijing_batch_folder_v1",
            "run_id": run_id,
            "task": task,
            "started_at": moment.isoformat(),
            "timezone": "UTC+08:00",
            "training_approved": False,
        }
        result = cls(root, metadata)
        result.write_json("run.json", metadata)
        return result

    @classmethod
    def resume(cls, root):
        root = Path(root).resolve()
        file = root / "records" / "run.json"
        metadata = json.loads(file.read_text(encoding="utf-8"))
        if metadata.get("run_id") != root.name:
            raise ValueError("Run identity does not match its directory")
        if metadata.get("naming_protocol") != "beijing_batch_folder_v1":
            raise ValueError("Unsupported naming protocol")
        return cls(root, metadata)

    def path(self, filename, *, section="records"):
        """Keep the supplied relative filename, including existing subfolders."""
        if section not in SECTIONS:
            raise ValueError("Unknown output section: " + section)
        relative = Path(filename)
        windows = PureWindowsPath(str(filename))
        if (relative.is_absolute() or windows.drive or windows.root
                or ".." in relative.parts or ".." in windows.parts):
            raise ValueError("Output must be a relative path within the batch")
        directory = (self.root / section).resolve()
        file = (directory / relative).resolve()
        if file == directory or not file.is_relative_to(directory):
            raise ValueError("Output must be a file within the batch section")
        return file

    def write_json(self, filename, value, *, section="records"):
        file = self.path(filename, section=section)
        text = _json(value)  # Validate before creating an output file.
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
        return file

    def save_image(self, image, filename, *, source, weather, variant, seed, kind,
                   section="images", details=None,
                   saved_at=None, **save_options):
        if section not in ("images", "review"):
            raise ValueError("Images belong in images/ or review/")
        file = self.path(filename, section=section)
        extension = file.suffix.lower().lstrip(".")
        formats = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}
        if extension not in formats:
            raise ValueError("Unsupported image extension: " + extension)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        moment = _time(saved_at)
        details = {} if details is None else details
        _json(details)
        file.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation rejects accidental repeats or an existing result.
        with file.open("xb") as handle:
            image.save(handle, format=formats[extension], **save_options)
        record = {
            "run_id": self.run_id, "path": file.relative_to(self.root).as_posix(),
            "saved_at": moment.isoformat(), "sha256": _sha(file),
            "bytes": file.stat().st_size, "source_id": str(source),
            "weather": str(weather), "variant": str(variant), "seed": seed,
            "kind": str(kind), "details": details,
            "supervision_status": "unverified", "training_approved": False,
        }
        with self.manifest.open("a", encoding="utf-8") as handle:
            handle.write(_json(record) + "\n")
        return file

    def iter_images(self):
        if self.manifest.exists():
            with self.manifest.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)

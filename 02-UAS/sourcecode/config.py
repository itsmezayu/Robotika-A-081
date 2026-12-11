"""Central configuration for the BNU YOLO26n object-detection robot.

Every hardware- and behaviour-dependent value lives here so the system can be
moved to another laptop or robot without editing the detection program.

Values can be overridden without touching this file:

1. A JSON file, by default ``bnu_config.json`` next to this script.
2. Environment variables prefixed with ``BNU_`` (e.g. ``BNU_COM_PORT=COM9``).

Lookup order: explicit argument -> environment variable -> config file -> default.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

try:  # pyserial is optional so detection can run in dry-run mode without it
    from serial.tools import list_ports
except Exception:  # pragma: no cover - handled at runtime
    list_ports = None


CONFIG_ENV_PREFIX = "BNU_"
DEFAULT_CONFIG_FILE = "bnu_config.json"


# --------------------------------------------------------------------------- #
# Serial command vocabulary
# --------------------------------------------------------------------------- #
# Single-letter commands are used on the wire. They are defined once here and
# mirrored in the firmware. Nothing outside this mapping is ever transmitted.
CMD_FORWARD = "F"
CMD_BACKWARD = "B"
CMD_LEFT = "L"
CMD_RIGHT = "R"
CMD_STOP = "S"
CMD_PING = "P"

VALID_COMMANDS = frozenset(
    {CMD_FORWARD, CMD_BACKWARD, CMD_LEFT, CMD_RIGHT, CMD_STOP, CMD_PING}
)

# Commands that make the robot move. Used by the fail-safe and by tests.
MOTION_COMMANDS = frozenset({CMD_FORWARD, CMD_BACKWARD, CMD_LEFT, CMD_RIGHT})


@dataclass
class Config:
    """All tunables for detection, decision making, and serial control."""

    # ---------------- model ----------------
    model_path: str = "yolo26n.pt"
    device: str = "cpu"          # "cpu", "0" for first CUDA device, or "auto"
    img_size: int = 640
    confidence_threshold: float = 0.40
    iou_threshold: float = 0.45

    # YOLO26 exposes a one-to-one head that skips NMS entirely.
    # nms=True  -> one-to-many head + NMS (default, slightly more accurate)
    # nms=False -> one-to-one head, end-to-end, no NMS pass
    use_nms: bool = True

    half_precision: bool = False  # only meaningful on CUDA

    # ---------------- target classes ----------------
    # Class names understood by the loaded weights. Mapped to weight class
    # indices at startup, so a typo fails loudly instead of silently detecting
    # nothing.
    target_classes: list[str] = field(
        default_factory=lambda: ["person", "chair", "bottle", "potted plant"]
    )

    # Tie-break order when several target classes are visible at once.
    # Earlier entry wins. Classes not listed are ranked last.
    class_priority: list[str] = field(
        default_factory=lambda: ["person", "chair", "bottle", "potted plant"]
    )

    # ---------------- camera ----------------
    camera_index: int = 0
    # Requested capture size. The driver may return something else; the actual
    # size is always read back and reported rather than assumed.
    frame_width: int = 640
    frame_height: int = 480
    camera_backend: str = "auto"      # auto | dshow | msmf | any
    camera_probe_limit: int = 5       # indices 0..N-1 tried during auto-detect

    # ---------------- serial ----------------
    com_port: str = "auto"        # "auto" scans for a likely controller
    baudrate: int = 115200
    serial_timeout: float = 1.0
    serial_write_timeout: float = 1.0
    serial_reconnect_interval: float = 3.0  # seconds between reopen attempts

    # ---------------- decision logic ----------------
    # Minimum frames a new decision must persist before it is transmitted.
    # Stops the robot twitching when a box flickers across a class boundary.
    debounce_frames: int = 5

    # Horizontal dead zone, as a fraction of frame width around the centre.
    # Inside the band the robot drives straight; outside it turns.
    center_deadzone: float = 0.12

    # A box whose height exceeds this fraction of the frame counts as "arrived":
    # the robot stops instead of driving into the object.
    stop_distance_ratio: float = 0.55

    # Motor speed sent with every motion command (0-255).
    motor_speed: int = 170

    # ---------------- runtime ----------------
    show_window: bool = True
    record_path: str = ""         # optional .mp4 output for the annotated stream
    log_dir: str = "logs"
    log_every_n_frames: int = 30  # 0 disables per-frame CSV logging
    dry_run: bool = False         # detect but never open the serial port

    # ------------------------------------------------------------------ #
    # Derived helpers
    # ------------------------------------------------------------------ #
    def resolved_speed(self) -> int:
        return max(0, min(255, int(self.motor_speed)))

    def to_dict(self) -> dict:
        return asdict(self)


def _coerce(raw: str, target_type):
    """Convert an environment string to the dataclass field type."""
    if target_type is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if target_type is int:
        return int(raw)
    if target_type is float:
        return float(raw)
    if target_type is list:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return raw


def load_config(
    path: str | os.PathLike[str] | None = None,
    overrides: dict | None = None,
) -> Config:
    """Build a Config from defaults, an optional JSON file, then overrides."""
    cfg = Config()
    known = {f.name: f.type for f in fields(Config)}

    candidates = []
    if path:
        candidates.append(Path(path))
    else:
        env_path = os.environ.get(f"{CONFIG_ENV_PREFIX}CONFIG_FILE")
        if env_path:
            candidates.append(Path(env_path))
        candidates.append(Path(__file__).resolve().parent / DEFAULT_CONFIG_FILE)

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Config file {candidate} is not valid JSON: {exc}") from exc
        for key, value in data.items():
            if key in known:
                setattr(cfg, key, value)
            elif not key.startswith("_"):
                # Keys beginning with an underscore are treated as comments.
                print(f"[config] ignoring unknown key in {candidate.name}: {key}", file=sys.stderr)
        break

    for name, ftype in known.items():
        env_value = os.environ.get(f"{CONFIG_ENV_PREFIX}{name.upper()}")
        if env_value is not None:
            try:
                setattr(cfg, name, _coerce(env_value, ftype))
            except (TypeError, ValueError) as exc:
                raise SystemExit(
                    f"Environment variable {CONFIG_ENV_PREFIX}{name.upper()}={env_value!r} "
                    f"is not a valid {ftype}: {exc}"
                ) from exc

    if overrides:
        for key, value in overrides.items():
            if key not in known:
                raise SystemExit(f"Unknown config override: {key}")
            if value is not None:
                setattr(cfg, key, value)

    return cfg


# --------------------------------------------------------------------------- #
# Hardware discovery
# --------------------------------------------------------------------------- #
def available_ports() -> list[str]:
    """Return serial device names, or an empty list when pyserial is absent."""
    if list_ports is None:
        return []
    return [p.device for p in list_ports.comports()]


def describe_ports() -> list[str]:
    """Human-readable listing used in error messages and startup logs."""
    if list_ports is None:
        return ["pyserial is not installed; cannot enumerate serial ports"]
    out = []
    for p in list_ports.comports():
        out.append(f"{p.device}  {p.description}  (hwid={p.hwid})")
    return out or ["no serial ports found"]


# Substrings that identify a USB-to-serial bridge commonly used by ESP32/Arduino
# boards. Bluetooth links are deliberately excluded: they show up as COM ports
# on Windows but are never the robot controller.
_BRIDGE_HINTS = (
    "ch340", "ch341", "cp210", "cp2102", "cp210x", "ft232", "ftdi",
    "silicon labs", "usb-serial", "usb serial", "arduino", "esp32", "wch",
)
_EXCLUDE_HINTS = ("bluetooth", "bthenum", "rfcomm")


def autodetect_port() -> str | None:
    """Pick the most likely robot controller port, or None if unsure.

    Prefers a recognised USB-serial bridge. Any USB serial device that is not a
    Bluetooth link is an acceptable second choice. Returns None rather than
    guessing when several equally plausible candidates exist, so the caller can
    report the ambiguity instead of talking to the wrong device.
    """
    if list_ports is None:
        return None

    strong, weak = [], []
    for p in list_ports.comports():
        haystack = f"{p.description or ''} {p.hwid or ''}".lower()
        if any(bad in haystack for bad in _EXCLUDE_HINTS):
            continue
        if any(hint in haystack for hint in _BRIDGE_HINTS):
            strong.append(p.device)
        elif "usb" in haystack:
            weak.append(p.device)

    for group in (strong, weak):
        if len(group) == 1:
            return group[0]
    return None


def find_camera(index: int | None = None, backend: str = "auto", limit: int = 5) -> int:
    """Return the index of a camera that actually delivers a frame.

    Raises RuntimeError with the probed indices when nothing opens, instead of
    returning a dead handle that fails later.
    """
    import cv2

    backends = {
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
        "auto": cv2.CAP_ANY,
    }
    api = backends.get(str(backend).lower(), cv2.CAP_ANY)

    if index is not None and index < 0:
        return index  # caller passed a non-camera source such as a video file

    order = [index] if index is not None else list(range(int(limit)))
    probed = []
    for candidate in order:
        cap = cv2.VideoCapture(candidate, api)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    return candidate
        finally:
            cap.release()
        probed.append(candidate)

    raise RuntimeError(
        f"No working camera found (probed indices {probed}). "
        "Another program may hold the camera, or it may be disabled in Windows privacy settings."
    )

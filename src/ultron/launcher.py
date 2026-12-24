"""What `Start Ultron.cmd` runs: start the Ultron desktop app from a console window,
and say plainly what is wrong when something is.

1. First start (no cloud-keys.env yet), or --setup: the setup questions (skippable).
2. Checks: which AI is set up, Ollama and the offline model, the window's packages.
   They only warn: Ultron can still start without each of them.
3. A copy already running: open its window; a stuck one: offer to stop it.
4. Start the desktop app (tray icon, orb, window) hidden, and follow desktop.log
   until Ultron is up, reports an error, or takes too long.

Exit code 0: Ultron is running. 1: it isn't (the console stays open to read why).
"""

from __future__ import annotations

import argparse
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ultron import first_run
from ultron.core.paths import get_config_dir

ROOT = Path(__file__).resolve().parents[2]
START_TIMEOUT_S = 240  # first start loads the server, the HUD and the voice models
EARS_GRACE_S = 45  # after the server is up, how long to wait for the microphone

# desktop.log lines worth showing while starting, as plain progress.
_PROGRESS = {
    "Starting OmniRoute": "Starting OmniRoute (model router)...",
    "Starting Ultron server": "Starting the Ultron server...",
    "Starting Ultron HUD": "Starting the Ultron window...",
    "Ears ready": "Microphone ready.",
}
_LINE = re.compile(r"^\S+ \S+ (?P<level>[A-Z]+) (?P<name>[\w.]+): (?P<msg>.*)$")
_PORTS = re.compile(r"Ultron uses API (\d+), HUD (\d+)")
_FAILED = ("Ultron isn't running", "keeps crashing", "Ultron desktop crashed")


@dataclass
class Check:
    ok: bool
    text: str
    fix: str = ""


def say(text: str = "") -> None:
    print(text, flush=True)


# -- checks -------------------------------------------------------------------------


def check_ai(keys: dict[str, str]) -> list[Check]:
    """Is there an AI to answer with?"""
    provider = keys.get("ULTRON_PROVIDER", "").strip().lower()
    table = first_run.providers()
    setup = f"run: {first_run.SETUP_HINT}"
    if provider:
        if provider not in table:
            return [Check(False, f"Unknown ULTRON_PROVIDER '{provider}'", setup)]
        _, key_name, _ = table[provider]
        found = [Check(True, f"AI: {provider}")]
        if not keys.get(key_name):
            found.append(
                Check(False, f"{key_name} is empty: cloud answers will fail", setup)
            )
        if provider == "custom" and not keys.get("ULTRON_API_BASE"):
            found.append(Check(False, "ULTRON_API_BASE is empty for 'custom'", setup))
        return found
    if first_run.omniroute_installed():
        return [Check(True, "AI: OmniRoute (model router)")]
    return [
        Check(
            False,
            "No cloud AI set up, and OmniRoute isn't installed: local model only",
            setup,
        )
    ]


def check_local(keys: dict[str, str]) -> list[Check]:
    """The Ollama Ultron will use (the keys file's OLLAMA_HOST wins, as in the app)
    and its two models: the one that answers, and the one that reads the screen."""
    setup = f"run: {first_run.SETUP_HINT}"
    found = []
    saved = keys.get("OLLAMA_HOST", "")
    url = first_run.ollama_url(saved or None)
    models = first_run.ollama_models(url)
    if models is None:
        found.append(
            Check(
                False,
                f"No Ollama at {url}: no local answers, no screen reading",
                "start Ollama (https://ollama.com/download), or set its address: "
                + setup,
            )
        )
        return found
    found.append(Check(True, f"Ollama at {url}"))
    chat = keys.get("OMNIROUTE_LOCAL_FALLBACK") or first_run.DEFAULT_LOCAL_MODEL
    vision = keys.get("ULTRON_VISION_MODEL") or first_run.DEFAULT_LOCAL_MODEL
    for what, model in (("Local model", chat), ("Screen-reading model", vision)):
        if what != "Local model" and model == chat:
            continue  # one model does both: checked once
        if first_run.has_model(models, model):
            found.append(Check(True, f"{what}: {model}"))
        else:
            found.append(
                Check(
                    False,
                    f"{what} {model} isn't in this Ollama",
                    f"{setup} to pick or download one, or: ollama pull {model}",
                )
            )
    return found


def check_install() -> list[Check]:
    found = []
    if not (ROOT / "frontend" / "node_modules").is_dir():
        found.append(
            Check(
                False,
                "The Ultron window's packages aren't installed",
                "cd frontend && npm install",
            )
        )
    if not shutil.which("node"):
        found.append(
            Check(
                False,
                "Node.js isn't on PATH: the Ultron window can't open",
                "install Node.js 22+ from https://nodejs.org, then open a new window",
            )
        )
    return found


def report(checks: list[Check]) -> None:
    for c in checks:
        say(f"  [{'OK' if c.ok else '!'}] {c.text}")
        if c.fix:
            say(f"       Fix: {c.fix}")


# -- a copy already running ---------------------------------------------------------


def desktop_processes() -> list:
    """Running Ultron desktop apps (the watchdog and its child), not this launcher."""
    import psutil

    found = []
    # ``ad_value=[]`` makes process_iter() yield an empty cmdline for processes
    # whose command line Windows refuses to read (protected/elevated ones), and
    # iterating with explicit error handling keeps a single unreadable process
    # (e.g. OSError [WinError 299]) from aborting the whole launch.
    try:
        iterator = psutil.process_iter(["pid", "cmdline"], ad_value=[])
    except TypeError:  # very old psutil without ad_value
        iterator = psutil.process_iter(["pid", "cmdline"])
    for p in iterator:
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
            pid = p.pid
        except (psutil.Error, OSError, TypeError, AttributeError):
            continue
        if "ultron.ultron_desktop" in cmd and pid != os.getpid():
            found.append(p)
    return found


def listening_ports(ports: list[int], wait_s: float = 0.25) -> list[int]:
    """Which of these local ports something listens on. All are tried at once, and
    within wait_s: on Windows a closed port is refused only after about 2 seconds, so
    one by one 10 closed ports took over 20 seconds."""
    pending: dict[socket.socket, int] = {}
    found: list[int] = []
    try:
        for port in ports:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setblocking(False)
            pending[sock] = port
            sock.connect_ex(("127.0.0.1", port))
        deadline = time.monotonic() + wait_s
        while pending and (left_s := deadline - time.monotonic()) > 0:
            _, writable, failed = select.select(
                [], list(pending), list(pending), left_s
            )
            for sock in set(writable) | set(failed):
                if sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) == 0:
                    found.append(pending[sock])
                del pending[sock]
                sock.close()
    finally:
        for sock in pending:
            sock.close()
    return sorted(found)


def server_up(port: int = 8000) -> bool:
    # The app moves to the next port when one is taken; only listening ones are asked.
    for p in listening_ports(list(range(port, port + 10))):
        try:
            r = httpx.get(f"http://127.0.0.1:{p}/v1/speech/health", timeout=2)
            if "available" in r.json():
                return True
        except (httpx.HTTPError, ValueError, TypeError):
            continue
    return False


def wait_for_start(procs: list) -> bool:
    """A copy that is still starting: wait until its server answers (True), until it
    exits, or until it has had START_TIMEOUT_S since it started (False). A second
    double-click must never stop a start that is going well."""
    import psutil

    try:
        started = min(p.create_time() for p in procs)
    except (psutil.Error, ValueError):
        return False
    if time.time() - started < START_TIMEOUT_S:
        say("An Ultron copy is still starting: waiting for it...")
    while time.time() - started < START_TIMEOUT_S:
        if server_up():
            return True
        if not any(p.is_running() for p in procs):
            return False
        time.sleep(1)
    return server_up()


def stop(procs: list) -> None:
    import psutil

    for p in procs:
        try:
            for c in p.children(recursive=True):
                c.terminate()
            p.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


# -- start and follow ---------------------------------------------------------------


def start_app() -> subprocess.Popen:
    exe = Path(sys.executable).with_name("pythonw.exe")
    if not exe.exists():
        exe = Path(sys.executable)
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    return subprocess.Popen(
        [str(exe), "-m", "ultron.ultron_desktop", "--open"],
        cwd=ROOT,
        creationflags=flags,
        close_fds=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def new_lines(log: Path, offset: int) -> tuple[list[str], int]:
    try:
        with log.open("rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], offset
    end = data.rfind(b"\n") + 1  # only whole lines; the rest is read next time
    text = data[:end].decode("utf-8", "replace")
    return text.splitlines(), offset + end


def follow(proc: subprocess.Popen, log: Path, offset: int) -> bool:
    """Show the app's progress until it is up (True) or has failed (False)."""
    port, up_at, start, ears = 8000, 0.0, time.time(), False
    while True:
        lines, offset = new_lines(log, offset)
        for line in lines:
            m = _LINE.match(line)
            if not m:
                continue
            level, msg = m["level"], m["msg"]
            if ports := _PORTS.search(msg):
                port = int(ports[1])
                say(f"  Ports taken by another app: using {port} and {ports[2]}")
            elif msg in _PROGRESS:
                say(f"  {_PROGRESS[msg]}")
            elif level in ("WARNING", "ERROR", "CRITICAL"):
                say(f"  [{'!' if level == 'WARNING' else 'X'}] {msg}")
            ears = ears or msg == "Ears ready"
            if level in ("ERROR", "CRITICAL") and msg.startswith(_FAILED):
                return False
        if proc.poll() is not None:
            say(f"  [X] Ultron stopped (exit code {proc.returncode}).")
            return False
        now = time.time()
        if not up_at and server_up(port):
            up_at = now
            say("  The Ultron server is up.")
        if up_at and ears:
            return True
        if up_at and now - up_at > EARS_GRACE_S:
            say("  [!] The microphone is still loading; Ultron is running anyway.")
            return True
        if now - start > START_TIMEOUT_S:
            say(f"  [X] Ultron didn't come up within {START_TIMEOUT_S // 60} minutes.")
            return False
        time.sleep(0.5)


def show_log_tail(log: Path, offset: int) -> None:
    lines, _ = new_lines(log, offset)
    if lines:
        say("")
        say(f"Last lines of {log}:")
        for line in lines[-15:]:
            say(f"  {line}")


# -- main ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="Start Ultron.cmd")
    ap.add_argument(
        "--setup", action="store_true", help="ask the setup questions again"
    )
    ap.add_argument("--no-start", action="store_true", help="setup and checks only")
    args = ap.parse_args(argv)

    say("Ultron")
    say("------")
    interactive = sys.stdin is not None and sys.stdin.isatty()
    try:
        first_run.ensure(force=args.setup, interactive=interactive, say=say)
    except OSError as e:
        say(f"[X] Couldn't write the settings file: {e}")
        return 1

    keys = first_run.read_keys()
    say("")
    say("Checking...")
    report(check_ai(keys) + check_local(keys) + check_install())
    if args.no_start:
        return 0

    say("")
    running = desktop_processes()
    if running and (server_up() or wait_for_start(running)):
        say("Ultron is already running: opening its window.")
        start_app()  # a second copy only brings the window to the front
        return 0
    running = desktop_processes()  # one that was starting may have exited meanwhile
    if running:
        say("[!] An Ultron copy is running but isn't working (no server).")
        say("    It has to stop before Ultron can start again.")
        if not interactive or not first_run._yes(input, "Stop it now?", False):
            say(
                "    Quit it from the tray icon (right-click > Quit), then start again."
            )
            return 1
        stop(running)
        if desktop_processes():
            say(
                "[X] It didn't stop. End pythonw.exe in Task Manager, then start again."
            )
            return 1
        say("  Stopped.")

    log = get_config_dir() / "desktop.log"
    offset = log.stat().st_size if log.exists() else 0
    say("Starting Ultron (the first start can take a minute)...")
    try:
        proc = start_app()
    except OSError as e:
        say(f"[X] Couldn't start Ultron: {e}")
        return 1
    if not follow(proc, log, offset):
        show_log_tail(log, offset)
        say("")
        say("Ultron didn't start. The lines above say why; desktop.log and")
        say(f"desktop-services.log in {get_config_dir()} have the details.")
        return 1
    say("")
    say('[OK] Ultron is running. Say "Ultron", or click the orb.')
    say("     The tray icon (near the clock) has Quit and other options.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

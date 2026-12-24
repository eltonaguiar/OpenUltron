"""Start Ultron.cmd's launcher: its checks, and how it reads the app starting up."""

from __future__ import annotations

import pytest

from ultron import first_run, launcher


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(launcher, "say", lambda text="": None)
    monkeypatch.setattr(launcher.time, "sleep", lambda s: None)


def texts(checks):
    return [(c.ok, c.text) for c in checks]


def test_provider_without_its_key_warns():
    found = launcher.check_ai({"ULTRON_PROVIDER": "nvidia"})
    assert (False, "NVIDIA_API_KEY is empty: cloud answers will fail") in texts(found)


def test_provider_with_its_key_is_fine():
    found = launcher.check_ai({"ULTRON_PROVIDER": "nvidia", "NVIDIA_API_KEY": "k"})
    assert all(c.ok for c in found)


def test_unknown_provider_warns():
    assert not launcher.check_ai({"ULTRON_PROVIDER": "nope"})[0].ok


def test_no_provider_and_no_omniroute_means_local_only(monkeypatch):
    monkeypatch.setattr(first_run, "omniroute_installed", lambda: False)
    (check,) = launcher.check_ai({})
    assert not check.ok and "local model only" in check.text


@pytest.fixture
def ollama(monkeypatch):
    """Fake Ollamas: address -> model names; nothing answers anywhere else."""
    found: dict[str, list[str]] = {}
    monkeypatch.setattr(
        first_run,
        "ollama_models",
        lambda url=None: found.get(first_run.ollama_url(url)),
    )
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return found


def test_missing_local_model_says_how_to_get_it(ollama):
    ollama["http://localhost:11434"] = ["other:latest"]
    checks = launcher.check_local({})
    assert texts(checks) == [
        (True, "Ollama at http://localhost:11434"),
        (False, "Local model qwen3.5:2b isn't in this Ollama"),
    ]
    assert checks[1].fix.endswith("ollama pull qwen3.5:2b")


def test_saved_ollama_and_models_are_checked(ollama):
    ollama["http://192.168.1.20:11434"] = ["coder:7b", "qwen3.5:2b"]
    keys = {
        "OLLAMA_HOST": "http://192.168.1.20:11434",
        "OMNIROUTE_LOCAL_FALLBACK": "coder:7b",
        "ULTRON_VISION_MODEL": "qwen3.5:2b",
    }
    assert texts(launcher.check_local(keys)) == [
        (True, "Ollama at http://192.168.1.20:11434"),
        (True, "Local model: coder:7b"),
        (True, "Screen-reading model: qwen3.5:2b"),
    ]


def test_missing_screen_reader_is_reported(ollama):
    ollama["http://localhost:11434"] = ["coder:7b"]
    keys = {"OMNIROUTE_LOCAL_FALLBACK": "coder:7b"}
    assert (False, "Screen-reading model qwen3.5:2b isn't in this Ollama") in texts(
        launcher.check_local(keys)
    )


def test_no_ollama_is_reported(ollama):
    (check,) = launcher.check_local({})
    assert not check.ok and "No Ollama at http://localhost:11434" in check.text


def test_ollamas_own_host_form_in_windows_is_fine(ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    ollama["http://localhost:11434"] = ["qwen3.5:2b"]
    assert launcher.check_local({})[0].ok


class Proc:
    def __init__(self, code=None):
        self.returncode = code

    def poll(self):
        return self.returncode


def line(level, msg):
    return f"2026-12-20 20:00:00,000 {level} ultron.desktop: {msg}\n"


def test_follow_succeeds_once_the_server_and_mic_are_up(tmp_path, monkeypatch):
    log = tmp_path / "desktop.log"
    log.write_text(line("INFO", "Starting Ultron server") + line("INFO", "Ears ready"))
    monkeypatch.setattr(launcher, "server_up", lambda port=8000: True)
    assert launcher.follow(Proc(), log, 0) is True


def test_follow_fails_on_the_apps_error(tmp_path, monkeypatch):
    log = tmp_path / "desktop.log"
    log.write_text(
        line("ERROR", "Ultron isn't running: The Ultron server didn't start")
    )
    monkeypatch.setattr(launcher, "server_up", lambda port=8000: False)
    assert launcher.follow(Proc(), log, 0) is False


def test_follow_fails_when_the_app_exits(tmp_path, monkeypatch):
    log = tmp_path / "desktop.log"
    log.write_text("")
    monkeypatch.setattr(launcher, "server_up", lambda port=8000: False)
    assert launcher.follow(Proc(code=1), log, 0) is False


def test_follow_reads_only_new_whole_lines(tmp_path):
    log = tmp_path / "desktop.log"
    log.write_bytes(b"old line\nnew line\npartial")
    lines, offset = launcher.new_lines(log, len(b"old line\n"))
    assert lines == ["new line"]
    assert offset == len(b"old line\nnew line\n")


# -- printing and the checks' other paths -------------------------------------------


UNPATCHED_SAY = launcher.say  # the autouse fixture silences launcher.say


def test_say_prints_a_line(capsys):
    UNPATCHED_SAY("hello")
    assert capsys.readouterr().out == "hello\n"


def test_custom_provider_without_its_address_warns():
    found = launcher.check_ai({"ULTRON_PROVIDER": "custom", "ULTRON_API_KEY": "k"})
    assert (False, "ULTRON_API_BASE is empty for 'custom'") in texts(found)


def test_installed_omniroute_is_the_ai_without_a_provider(monkeypatch):
    monkeypatch.setattr(first_run, "omniroute_installed", lambda: True)
    assert texts(launcher.check_ai({})) == [(True, "AI: OmniRoute (model router)")]


def test_install_check_finds_missing_packages_and_node(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    found = texts(launcher.check_install())
    assert (False, "The Ultron window's packages aren't installed") in found
    assert (False, "Node.js isn't on PATH: the Ultron window can't open") in found


def test_install_check_is_quiet_when_all_is_there(tmp_path, monkeypatch):
    (tmp_path / "frontend" / "node_modules").mkdir(parents=True)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.shutil, "which", lambda name: "node.exe")
    assert launcher.check_install() == []


def test_report_shows_each_check_and_its_fix(monkeypatch):
    printed_lines = []
    monkeypatch.setattr(launcher, "say", lambda text="": printed_lines.append(text))
    launcher.report(
        [launcher.Check(True, "fine"), launcher.Check(False, "bad", "do x")]
    )
    assert printed_lines == ["  [OK] fine", "  [!] bad", "       Fix: do x"]


# -- a copy already running ---------------------------------------------------------


class FakeProcess:
    """A psutil.Process stand-in: its command line, start time and what it did."""

    def __init__(self, pid, cmdline, started=0.0, running=True, children=()):
        self.pid, self.info = pid, {"pid": pid, "cmdline": cmdline}
        self.started, self.running = started, running
        self.child_processes = list(children)
        self.terminated = False

    def create_time(self):
        return self.started

    def is_running(self):
        return self.running

    def children(self, recursive=False):
        return self.child_processes

    def terminate(self):
        self.terminated = True


def test_desktop_processes_are_only_ultrons_app_and_not_this_launcher(monkeypatch):
    import psutil

    tray = FakeProcess(11, ["pythonw", "-m", "ultron.ultron_desktop", "--open"])
    this_launcher = FakeProcess(launcher.os.getpid(), ["x", "ultron.ultron_desktop"])
    other_app = FakeProcess(12, ["notepad.exe"])
    no_cmdline = FakeProcess(13, None)
    unreadable_cmdline = FakeProcess(14, [None])  # " ".join raises TypeError
    monkeypatch.setattr(
        psutil,
        "process_iter",
        lambda attrs, ad_value=None: [
            tray,
            this_launcher,
            other_app,
            no_cmdline,
            unreadable_cmdline,
        ],
    )
    assert launcher.desktop_processes() == [tray]


def test_desktop_processes_asks_psutil_for_ad_value(monkeypatch):
    """process_iter must pass ad_value so unreadable processes don't abort iteration."""
    import psutil

    seen = {}

    def fake_process_iter(attrs, ad_value=None):
        seen["attrs"] = attrs
        seen["ad_value"] = ad_value
        return []

    monkeypatch.setattr(psutil, "process_iter", fake_process_iter)
    assert launcher.desktop_processes() == []
    assert seen["ad_value"] == []
    assert "cmdline" in seen["attrs"]


def test_desktop_processes_survives_a_process_raising_oserror(monkeypatch):
    """A process whose info access raises OSError (e.g. WinError 299) is skipped."""
    import psutil

    class BrokenProcess:
        pid = 4242
        info = {}

        def __getattr__(self, name):
            raise OSError(22, "Access is denied", None, 5)  # WinError 5/299 class

    tray = FakeProcess(21, ["pythonw", "-m", "ultron.ultron_desktop", "--open"])
    monkeypatch.setattr(
        psutil,
        "process_iter",
        lambda attrs, ad_value=None: [BrokenProcess(), tray],
    )
    assert launcher.desktop_processes() == [tray]


def test_desktop_processes_survives_process_iter_without_ad_value(monkeypatch):
    """Older psutil without ad_value still works (TypeError fallback)."""
    import psutil

    tray = FakeProcess(22, ["pythonw", "-m", "ultron.ultron_desktop", "--open"])

    def legacy_process_iter(attrs):
        return [tray]

    monkeypatch.setattr(psutil, "process_iter", legacy_process_iter)
    assert launcher.desktop_processes() == [tray]


def test_stop_ends_each_copy_and_its_children(monkeypatch):
    import psutil

    child = FakeProcess(2, ["vite"])
    tray = FakeProcess(1, ["ultron.ultron_desktop"], children=[child])
    waited = []
    monkeypatch.setattr(
        psutil, "wait_procs", lambda procs, timeout: waited.extend(procs)
    )
    launcher.stop([tray])
    assert tray.terminated and child.terminated and waited == [tray]


def test_stop_skips_a_copy_that_already_exited(monkeypatch):
    import psutil

    class ExitedProcess(FakeProcess):
        def children(self, recursive=False):
            raise psutil.NoSuchProcess(self.pid)

    monkeypatch.setattr(psutil, "wait_procs", lambda procs, timeout: None)
    launcher.stop([ExitedProcess(1, ["ultron.ultron_desktop"])])  # no error


def test_listening_ports_finds_an_open_port_quickly():
    import socket
    import time

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        open_port = listener.getsockname()[1]
        started = time.monotonic()
        found = launcher.listening_ports([open_port - 1, open_port, open_port + 1])
        elapsed_s = time.monotonic() - started
    assert open_port in found
    assert elapsed_s < 1.5  # one by one, closed ports take about 2 s each on Windows


def test_server_up_asks_only_listening_ports(monkeypatch):
    asked_urls = []

    class Health:
        def json(self):
            return {"available": True}

    monkeypatch.setattr(launcher, "listening_ports", lambda ports: [8001, 8002])

    def fake_get(url, timeout):
        asked_urls.append(url)
        if ":8001/" in url:
            raise launcher.httpx.ConnectError("not ultron")
        return Health()

    monkeypatch.setattr(launcher.httpx, "get", fake_get)
    assert launcher.server_up() is True
    assert [u.split("/")[2] for u in asked_urls] == ["127.0.0.1:8001", "127.0.0.1:8002"]


def test_server_up_is_false_when_nothing_listens(monkeypatch):
    monkeypatch.setattr(launcher, "listening_ports", lambda ports: [])
    assert launcher.server_up() is False


@pytest.fixture
def clock(monkeypatch):
    """A fake time.time that moves on 1 s with each sleep."""
    now = {"s": 1000.0}
    monkeypatch.setattr(launcher.time, "time", lambda: now["s"])
    monkeypatch.setattr(launcher.time, "sleep", lambda s: now.update(s=now["s"] + s))
    return now


def test_wait_for_start_waits_for_a_copy_that_is_starting(clock, monkeypatch):
    answers = iter([False, False, True])
    monkeypatch.setattr(launcher, "server_up", lambda: next(answers))
    starting = FakeProcess(1, ["ultron.ultron_desktop"], started=clock["s"] - 5)
    assert launcher.wait_for_start([starting]) is True


def test_wait_for_start_stops_when_the_copy_exits(clock, monkeypatch):
    monkeypatch.setattr(launcher, "server_up", lambda: False)
    exited = FakeProcess(1, ["x"], started=clock["s"] - 5, running=False)
    assert launcher.wait_for_start([exited]) is False


def test_wait_for_start_gives_up_after_the_start_timeout(clock, monkeypatch):
    monkeypatch.setattr(launcher, "server_up", lambda: False)
    starting = FakeProcess(1, ["x"], started=clock["s"] - 5)
    assert launcher.wait_for_start([starting]) is False
    assert clock["s"] >= starting.started + launcher.START_TIMEOUT_S


def test_wait_for_start_does_not_wait_for_an_old_stuck_copy(clock, monkeypatch):
    printed_lines = []
    monkeypatch.setattr(launcher, "say", lambda text="": printed_lines.append(text))
    monkeypatch.setattr(launcher, "server_up", lambda: False)
    stuck = FakeProcess(1, ["x"], started=clock["s"] - 3600)
    assert launcher.wait_for_start([stuck]) is False
    assert clock["s"] == 1000.0 and printed_lines == []  # no wait, no "waiting"


def test_wait_for_start_of_a_process_that_vanished(monkeypatch):
    import psutil

    class VanishedProcess(FakeProcess):
        def create_time(self):
            raise psutil.NoSuchProcess(self.pid)

    assert launcher.wait_for_start([VanishedProcess(1, ["x"])]) is False


# -- start and follow ---------------------------------------------------------------


def test_start_app_runs_the_desktop_app_hidden_and_detached(monkeypatch):
    started_commands = []
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda cmd, **kw: started_commands.append((cmd, kw)) or Proc(),
    )
    launcher.start_app()
    ((cmd, kw),) = started_commands
    assert cmd[1:] == ["-m", "ultron.ultron_desktop", "--open"]
    assert kw["stdin"] is launcher.subprocess.DEVNULL


def test_start_app_falls_back_to_python_without_pythonw(monkeypatch, tmp_path):
    python = tmp_path / "python.exe"
    monkeypatch.setattr(launcher.sys, "executable", str(python))
    started_commands = []
    monkeypatch.setattr(
        launcher.subprocess, "Popen", lambda cmd, **kw: started_commands.append(cmd)
    )
    launcher.start_app()
    assert started_commands[0][0] == str(python)


def test_new_lines_of_a_missing_log(tmp_path):
    assert launcher.new_lines(tmp_path / "missing.log", 5) == ([], 5)


@pytest.fixture
def printed(monkeypatch):
    printed_lines = []
    monkeypatch.setattr(launcher, "say", lambda text="": printed_lines.append(text))
    return printed_lines


def test_follow_shows_progress_ports_and_warnings(tmp_path, monkeypatch, printed):
    log = tmp_path / "desktop.log"
    log.write_text(
        "not a log line\n"
        + line("INFO", "Default ports are used; Ultron uses API 8001, HUD 5174")
        + line("INFO", "Starting Ultron server")
        + line("WARNING", "OmniRoute didn't start")
        + line("ERROR", "Something else went wrong")
        + line("INFO", "Ears ready")
    )
    asked_ports = []
    monkeypatch.setattr(
        launcher, "server_up", lambda port=8000: asked_ports.append(port) or True
    )
    assert launcher.follow(Proc(), log, 0) is True
    assert asked_ports == [8001]
    assert printed == [
        "  Ports taken by another app: using 8001 and 5174",
        "  Starting the Ultron server...",
        "  [!] OmniRoute didn't start",
        "  [X] Something else went wrong",
        "  Microphone ready.",
        "  The Ultron server is up.",
    ]


def test_follow_waits_for_the_mic_only_so_long(tmp_path, monkeypatch, clock, printed):
    log = tmp_path / "desktop.log"
    log.write_text("")
    monkeypatch.setattr(launcher, "server_up", lambda port=8000: True)
    assert launcher.follow(Proc(), log, 0) is True
    assert printed[-1].startswith("  [!] The microphone is still loading")


def test_follow_gives_up_after_the_start_timeout(tmp_path, monkeypatch, clock, printed):
    log = tmp_path / "desktop.log"
    log.write_text("")
    monkeypatch.setattr(launcher, "server_up", lambda port=8000: False)
    assert launcher.follow(Proc(), log, 0) is False
    assert printed[-1] == "  [X] Ultron didn't come up within 4 minutes."


def test_show_log_tail_prints_the_last_15_lines(tmp_path, printed):
    log = tmp_path / "desktop.log"
    log.write_text("".join(f"line {n}\n" for n in range(20)))
    launcher.show_log_tail(log, 0)
    assert printed[:2] == ["", f"Last lines of {log}:"]
    assert printed[2:] == [f"  line {n}" for n in range(5, 20)]


def test_show_log_tail_of_an_empty_log_prints_nothing(tmp_path, printed):
    log = tmp_path / "desktop.log"
    log.write_text("")
    launcher.show_log_tail(log, 0)
    assert printed == []


# -- main ---------------------------------------------------------------------------


class Console:
    """sys.stdin as a console (isatty) or as a pipe."""

    def __init__(self, is_console):
        self.is_console = is_console

    def isatty(self):
        return self.is_console


@pytest.fixture
def start(monkeypatch, tmp_path):
    """main() with its parts faked; the state says what happens and what was done."""
    state = {
        "running": [],
        "server_up": False,
        "started_copy": False,
        "follow_result": True,
        "answers": [],
        "start_error": None,
        "stopped": [],
        "still_running_after_stop": False,
        "app_starts": 0,
    }
    monkeypatch.setattr(first_run, "ensure", lambda **kw: tmp_path / "keys.env")
    monkeypatch.setattr(first_run, "read_keys", lambda: {})
    for check in ("check_ai", "check_local"):
        monkeypatch.setattr(launcher, check, lambda keys: [])
    monkeypatch.setattr(launcher, "check_install", lambda: [])
    monkeypatch.setattr(launcher, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(launcher.sys, "stdin", Console(True))

    def desktop_processes():
        if state["stopped"] and not state["still_running_after_stop"]:
            return []
        return state["running"]

    def start_app():
        if state["start_error"]:
            raise state["start_error"]
        state["app_starts"] += 1
        return Proc()

    monkeypatch.setattr(launcher, "desktop_processes", desktop_processes)
    monkeypatch.setattr(launcher, "server_up", lambda: state["server_up"])
    monkeypatch.setattr(launcher, "wait_for_start", lambda procs: state["started_copy"])
    monkeypatch.setattr(launcher, "stop", lambda procs: state["stopped"].extend(procs))
    monkeypatch.setattr(launcher, "start_app", start_app)
    monkeypatch.setattr(
        launcher, "follow", lambda proc, log, offset: state["follow_result"]
    )
    monkeypatch.setattr("builtins.input", lambda question: state["answers"].pop(0))
    return state


def test_main_starts_ultron(start, printed):
    assert launcher.main([]) == 0
    assert start["app_starts"] == 1
    assert printed[-2].startswith("[OK] Ultron is running")


def test_main_with_no_start_only_checks(start):
    assert launcher.main(["--no-start"]) == 0
    assert start["app_starts"] == 0


def test_main_reports_a_settings_file_it_cant_write(start, monkeypatch, printed):
    def failing_ensure(**kw):
        raise PermissionError("denied")

    monkeypatch.setattr(first_run, "ensure", failing_ensure)
    assert launcher.main([]) == 1
    assert printed[-1] == "[X] Couldn't write the settings file: denied"


def test_main_opens_the_window_of_a_running_copy(start):
    start.update(running=[FakeProcess(1, ["x"])], server_up=True)
    assert launcher.main([]) == 0
    assert start["app_starts"] == 1 and start["stopped"] == []


def test_a_second_double_click_waits_for_the_running_start(start):
    start.update(running=[FakeProcess(1, ["x"])], started_copy=True)
    assert launcher.main([]) == 0
    assert start["stopped"] == []  # never stopped, and no question asked


def test_a_stuck_copy_is_kept_when_the_user_just_presses_enter(start, printed):
    start.update(running=[FakeProcess(1, ["x"])], answers=[""])
    assert launcher.main([]) == 1
    assert start["stopped"] == [] and start["app_starts"] == 0
    assert "Quit it from the tray icon" in printed[-1]


def test_a_stuck_copy_is_kept_without_a_console(start, monkeypatch):
    monkeypatch.setattr(launcher.sys, "stdin", Console(False))
    start.update(running=[FakeProcess(1, ["x"])])
    assert launcher.main([]) == 1 and start["stopped"] == []


def test_a_stuck_copy_is_stopped_when_the_user_says_yes(start, printed):
    stuck = FakeProcess(1, ["x"])
    start.update(running=[stuck], answers=["y"])
    assert launcher.main([]) == 0
    assert start["stopped"] == [stuck] and start["app_starts"] == 1
    assert "  Stopped." in printed


def test_a_copy_that_wont_stop_is_reported(start, printed):
    start.update(
        running=[FakeProcess(1, ["x"])], answers=["y"], still_running_after_stop=True
    )
    assert launcher.main([]) == 1
    assert printed[-1].startswith("[X] It didn't stop.")


def test_main_reports_an_app_that_cant_start(start, printed):
    start["start_error"] = OSError("no pythonw")
    assert launcher.main([]) == 1
    assert printed[-1] == "[X] Couldn't start Ultron: no pythonw"


def test_main_reports_a_failed_start_with_the_log(start, tmp_path, printed):
    (tmp_path / "desktop.log").write_text("")
    start["follow_result"] = False
    assert launcher.main([]) == 1
    assert "Ultron didn't start." in printed[-2]


def test_start_ultron_cmd_runs_the_module(monkeypatch, tmp_path):
    """`python -m ultron.launcher` is what Start Ultron.cmd runs."""
    import runpy
    import warnings

    monkeypatch.setattr(first_run, "ensure", lambda **kw: tmp_path / "keys.env")
    monkeypatch.setattr(first_run, "read_keys", lambda: {})
    monkeypatch.setattr(first_run, "omniroute_installed", lambda: True)
    monkeypatch.setattr(first_run, "ollama_models", lambda url=None: ["qwen3.5:2b"])
    monkeypatch.setattr(launcher.sys, "argv", ["launcher", "--no-start"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # already imported: expected
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_module("ultron.launcher", run_name="__main__")
    assert exit_info.value.code == 0

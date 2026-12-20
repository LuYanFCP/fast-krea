"""Process manager for the native fast-krea engine.

The engine is a standalone C++/CUDA executable. It exposes two ways of running it:

* ``--serve``  — keep the models resident in VRAM and answer JSON-lines requests on
  stdin/stdout (replies are prefixed with ``@@FK@@`` so they can be told apart from
  the human-readable engine log). This is what the ComfyUI nodes use: ~1-2 s per
  image after a one-off model load.
* one-shot CLI — a fresh process per image (~14 s of model loading every time). Used
  as a fallback when the serve process cannot be started or dies unexpectedly.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL_PREFIX = "@@FK@@"
PLUGIN_DIR = Path(__file__).resolve().parent

# Seconds to wait for the engine to load models and report "ready".
STARTUP_TIMEOUT = float(os.environ.get("FK_STARTUP_TIMEOUT", "600"))
# Seconds to wait for a single generation request.
REQUEST_TIMEOUT = float(os.environ.get("FK_REQUEST_TIMEOUT", "1800"))
# Automatically release VRAM after this many idle seconds (0 = keep models resident).
IDLE_TIMEOUT = float(os.environ.get("FK_IDLE_TIMEOUT", "0"))
# Set FK_LOG=0 to silence the engine log echoed to the ComfyUI console.
ECHO_LOG = os.environ.get("FK_LOG", "1") not in ("0", "false", "False", "")


class FastKreaError(RuntimeError):
    """Raised when the native engine cannot fulfil a request."""


def log(message: str) -> None:
    print(f"[fast-krea] {message}", file=sys.stderr, flush=True)


def _windows_no_window() -> Dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def find_executable(explicit: str = "") -> Optional[Path]:
    """Locates fast-krea(.exe): explicit path, $FK_EXE, plugin build dir, then PATH."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_exe = os.environ.get("FK_EXE")
    if env_exe:
        candidates.append(Path(env_exe))
    for sub in ("build", "bin", "."):
        for name in ("fast-krea.exe", "fast-krea"):
            candidates.append(PLUGIN_DIR / sub / name)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    which = shutil.which("fast-krea")
    return Path(which) if which else None


@dataclass
class LaunchConfig:
    """Launch-time (load-time) engine parameters. Changing any of them reloads models."""

    model_dir: str = "models"
    dit: str = ""
    text_encoder: str = ""
    tokenizer_dir: str = ""
    vae: str = ""
    loras: List[Tuple[str, float]] = field(default_factory=list)
    residency: str = "auto"  # auto | resident | staged
    max_resident_blocks: int = -1
    lora_mode: str = "side"  # side | merge (side = runtime BF16 branch, no re-quantization)
    prompt_cache: bool = True

    def argv(self) -> List[str]:
        args = ["--model-dir", self.model_dir]
        if self.dit:
            args += ["--dit", self.dit]
        if self.text_encoder:
            args += ["--te", self.text_encoder]
        if self.tokenizer_dir:
            args += ["--tokenizer", self.tokenizer_dir]
        if self.vae:
            args += ["--vae", self.vae]
        for path, strength in self.loras:
            args += ["--lora", f"{path}:{strength:g}"]
        if self.residency == "resident":
            args.append("--resident")
        elif self.residency == "staged":
            args.append("--staged")
        if self.max_resident_blocks >= 0:
            args += ["--max-resident-blocks", str(int(self.max_resident_blocks))]
        args += ["--lora-mode", self.lora_mode]
        if not self.prompt_cache:
            args.append("--no-prompt-cache")
        return args

    def key(self) -> str:
        return json.dumps(
            {
                "model_dir": self.model_dir,
                "dit": self.dit,
                "te": self.text_encoder,
                "tokenizer": self.tokenizer_dir,
                "vae": self.vae,
                "loras": [[p, round(float(s), 6)] for p, s in self.loras],
                "residency": self.residency,
                "max_resident_blocks": int(self.max_resident_blocks),
                "lora_mode": self.lora_mode,
                "prompt_cache": bool(self.prompt_cache),
            },
            sort_keys=True,
        )


@dataclass
class MossLaunchConfig:
    """Launch-time settings for a resident MOSS-Image-SFT ``--serve`` process."""

    model_dir: str = ""
    moss_dir: str = ""
    fp8_dit: bool = True
    fp8_attn: bool = True
    prompt_cache: bool = True

    def argv(self) -> List[str]:
        args = ["--model", "moss"]
        if self.moss_dir:
            p = Path(self.moss_dir)
            args += [
                "--dit", str(p / "transformer"),
                "--te", str(p / "text_encoder"),
                "--tokenizer", str(p / "tokenizer"),
                "--vae", str(p / "vae" / "diffusion_pytorch_model.safetensors"),
            ]
        elif self.model_dir:
            args += ["--model-dir", str(self.model_dir)]
        if self.fp8_dit:
            args.append("--fp8-dit")
        if self.fp8_attn:
            args.append("--fp8-attn")
        if not self.prompt_cache:
            args.append("--no-prompt-cache")
        return args

    def key(self) -> str:
        return json.dumps(
            {
                "model": "moss",
                "model_dir": self.model_dir,
                "moss_dir": self.moss_dir,
                "fp8_dit": bool(self.fp8_dit),
                "fp8_attn": bool(self.fp8_attn),
                "prompt_cache": bool(self.prompt_cache),
            },
            sort_keys=True,
        )


@dataclass
class Qwen21LaunchConfig:
    """Launch-time settings for a resident Qwen-Image-2.1-Turbo ``--serve`` process."""

    model_dir: str = ""
    qwen21_dir: str = ""
    dit_path: str = ""
    loras: List[Tuple[str, float]] = field(default_factory=list)
    lora_mode: str = "merge"
    max_resident_blocks: int = -1
    prompt_cache: bool = True

    def argv(self) -> List[str]:
        args = ["--model", "qwen21"]
        if self.model_dir:
            args += ["--model-dir", str(self.model_dir)]
        if self.qwen21_dir:
            args += ["--qwen21-dir", str(self.qwen21_dir)]
        if self.dit_path:
            args += ["--dit", str(self.dit_path)]
        if self.loras:
            for path, strength in self.loras:
                if path:
                    args += ["--lora", f"{path}:{float(strength):g}"]
            if self.lora_mode in ("merge", "side"):
                args += ["--lora-mode", self.lora_mode]
        if self.max_resident_blocks >= 0:
            args += ["--max-resident-blocks", str(int(self.max_resident_blocks))]
        if not self.prompt_cache:
            args.append("--no-prompt-cache")
        return args

    def key(self) -> str:
        return json.dumps(
            {
                "model": "qwen21",
                "model_dir": self.model_dir,
                "qwen21_dir": self.qwen21_dir,
                "dit_path": self.dit_path,
                "loras": [[p, round(float(s), 6)] for p, s in self.loras],
                "lora_mode": self.lora_mode,
                "max_resident_blocks": int(self.max_resident_blocks),
                "prompt_cache": bool(self.prompt_cache),
            },
            sort_keys=True,
        )


class ServeProcess:
    """A resident ``fast-krea --serve`` process speaking the JSON-lines protocol."""

    def __init__(self, exe: Path, launch: LaunchConfig, cwd: Optional[str] = None):
        self.exe = exe
        self.launch = launch
        self.cwd = cwd or str(PLUGIN_DIR)
        self.proc: Optional[subprocess.Popen] = None
        self.ready_info: Dict[str, Any] = {}
        self._events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._next_id = 0
        self._log_tail: List[str] = []
        self.last_used = time.time()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        argv = [str(self.exe)] + self.launch.argv() + ["--serve"]
        log(f"starting engine: {' '.join(argv)}")
        self.proc = subprocess.Popen(
            argv,
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **_windows_no_window(),
        )
        self._reader = threading.Thread(target=self._read_stdout, name="fast-krea-serve", daemon=True)
        self._reader.start()

    def _read_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:
                line = raw.rstrip("\r\n")
                if line.startswith(PROTOCOL_PREFIX):
                    try:
                        self._events.put(json.loads(line[len(PROTOCOL_PREFIX):]))
                    except json.JSONDecodeError:
                        log(f"malformed protocol line: {line!r}")
                    continue
                self._log_tail.append(line)
                if len(self._log_tail) > 80:
                    del self._log_tail[:-80]
                if ECHO_LOG:
                    log(line)
        except Exception as exc:  # pragma: no cover - reader thread safety net
            log(f"engine log reader stopped: {exc}")
        finally:
            self._events.put({"event": "eof"})

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.alive and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if self.alive:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        except Exception as exc:  # pragma: no cover
            log(f"error while stopping engine: {exc}")
        finally:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            self.proc = None
            log("engine stopped")

    # -- protocol ----------------------------------------------------------
    def _next_event(self, deadline: float) -> Dict[str, Any]:
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise FastKreaError("timed out waiting for the engine")
            try:
                msg = self._events.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                if not self.alive:
                    raise FastKreaError(self._failure_message("engine exited unexpectedly"))
                continue
            if msg.get("event") == "eof":
                raise FastKreaError(self._failure_message("engine closed its output stream"))
            return msg

    def _failure_message(self, reason: str) -> str:
        rc = self.proc.poll() if self.proc else None
        tail = "\n".join(self._log_tail[-15:])
        return f"{reason} (exit code {rc})\n--- engine log tail ---\n{tail}"

    def wait_ready(self, timeout: float = STARTUP_TIMEOUT) -> Dict[str, Any]:
        deadline = time.time() + timeout
        while True:
            msg = self._next_event(deadline)
            if msg.get("event") == "ready":
                self.ready_info = msg
                return msg
            if msg.get("ok") is False:
                raise FastKreaError(f"engine reported an error during startup: {msg.get('error')}")

    def request(
        self,
        payload: Dict[str, Any],
        timeout: float = REQUEST_TIMEOUT,
        on_progress: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if not self.alive or self.proc is None or self.proc.stdin is None:
            raise FastKreaError(self._failure_message("engine is not running"))
        self._next_id += 1
        message = dict(payload)
        message["id"] = self._next_id
        try:
            self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise FastKreaError(self._failure_message(f"failed to send request: {exc}")) from exc
        deadline = time.time() + timeout
        while True:
            msg = self._next_event(deadline)
            if msg.get("event") == "progress":
                if on_progress is not None:
                    try:
                        on_progress(int(msg.get("step", 0)), int(msg.get("total", 0)))
                    except Exception:
                        pass
                continue
            if msg.get("id") == message["id"]:
                self.last_used = time.time()
                return msg


def run_oneshot(exe: Path, launch: LaunchConfig, request: Dict[str, Any],
                timeout: float = REQUEST_TIMEOUT) -> Dict[str, Any]:
    """Fallback: run the CLI once (models are reloaded on every call)."""
    argv = [str(exe)] + launch.argv() + [
        "--prompt", str(request.get("prompt", "")),
        "--output", str(request.get("out", "")),
        "--seed", str(int(request.get("seed", 42))),
        "--width", str(int(request.get("width", 1024))),
        "--height", str(int(request.get("height", 1024))),
        "--steps", str(int(request.get("steps", 8))),
        "--cfg", str(float(request.get("cfg", 0.0))),
        "--mu", str(float(request.get("mu", -1.0))),
        "--fp4-mode", str(request.get("fp4_mode", "all")),
    ]
    if request.get("neg_prompt"):
        argv += ["--neg-prompt", str(request["neg_prompt"])]
    if request.get("init_image"):
        argv += ["--init-image", str(request["init_image"])]
        argv += ["--denoise", str(float(request.get("denoise", 1.0)))]
    if request.get("mask"):
        argv += ["--mask", str(request["mask"])]
        argv += ["--mask-blur", str(int(request.get("mask_blur", 1)))]
    if request.get("fp8_attn"):
        argv.append("--fp8-attn")
    if request.get("cuda_graph") is False:
        argv.append("--no-cuda-graph")
    tiled = request.get("tiled_vae", -1)
    if tiled == 1:
        argv.append("--tiled-vae")
    elif tiled == 0:
        argv.append("--no-tiled-vae")

    log("running one-shot CLI fallback (models will be reloaded)")
    try:
        completed = subprocess.run(
            argv,
            cwd=str(PLUGIN_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **_windows_no_window(),
        )
    except subprocess.TimeoutExpired as exc:
        raise FastKreaError(f"fast-krea timed out after {timeout:.0f}s") from exc

    if ECHO_LOG and completed.stdout:
        for line in completed.stdout.splitlines()[-40:]:
            log(line)
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout or "").splitlines()[-20:])
        raise FastKreaError(f"fast-krea exited with code {completed.returncode}\n{tail}")
    out_path = str(request.get("out", ""))
    if not out_path or not os.path.isfile(out_path):
        raise FastKreaError(f"fast-krea did not produce {out_path!r}")
    return {"ok": True, "out": out_path, "mode": "oneshot"}


class EngineManager:
    """Keeps at most one resident engine process alive, keyed by launch config."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[ServeProcess] = None
        self._key: Optional[Tuple[str, str]] = None
        self._watchdog = threading.Thread(target=self._idle_watchdog, name="fast-krea-idle", daemon=True)
        self._watchdog.start()
        atexit.register(self.shutdown)

    # -- public API --------------------------------------------------------
    def generate(self, launch: LaunchConfig, request: Dict[str, Any],
                 exe_hint: str = "", allow_oneshot_fallback: bool = True,
                 on_progress: Optional[Any] = None) -> Dict[str, Any]:
        exe = find_executable(exe_hint)
        if exe is None:
            raise FastKreaError(
                "fast-krea executable not found. Build it (cmake --build build) or set the "
                "FK_EXE environment variable / the 'executable' input of the loader node."
            )
        with self._lock:
            key = (str(exe), launch.key())
            if self._proc is None or not self._proc.alive or self._key != key:
                self._stop_locked()
                proc = ServeProcess(exe, launch)
                try:
                    proc.start()
                    proc.wait_ready()
                except FastKreaError as exc:
                    proc.stop()
                    if not allow_oneshot_fallback:
                        raise
                    log(f"could not start the resident engine ({exc}); using one-shot CLI")
                    return run_oneshot(exe, launch, request)
                self._proc = proc
                self._key = key

            try:
                reply = self._proc.request(request, on_progress=on_progress)
            except FastKreaError as exc:
                log(f"resident engine request failed: {exc}")
                self._stop_locked()
                if not allow_oneshot_fallback:
                    raise
                return run_oneshot(exe, launch, request)

            if not reply.get("ok"):
                raise FastKreaError(str(reply.get("error", "unknown engine error")))
            reply.setdefault("mode", "serve")
            return reply

    def shutdown(self) -> None:
        with self._lock:
            self._stop_locked()

    def generate_qwen21(
        self,
        prompt: str,
        out_path: str,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
        model_dir: str = "",
        qwen21_dir: str = "",
        ref_images: Optional[List[str]] = None,
        mask_path: str = "",
        mask_blur: int = 1,
        loras: Optional[List[Tuple[str, float]]] = None,
        lora_mode: str = "merge",
        lora_scale: float = 1.0,
        max_resident_blocks: int = -1,
        tiled_vae: int = -1,
        prompt_cache: bool = True,
        dit_path: str = "",
        exe_hint: str = "",
        timeout: float = REQUEST_TIMEOUT,
        allow_oneshot_fallback: bool = True,
        on_progress: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run Qwen-Image-2.1-Turbo T2I / multi-ref I2I via a resident ``--serve`` process.

        Shares the same process slot as Krea-2 so switching models automatically releases
        the previous engine's VRAM before starting the new one.
        """
        exe = find_executable(exe_hint)
        if exe is None:
            raise FastKreaError(
                "fast-krea executable not found. Build it (cmake --build build) or set FK_EXE."
            )
        launch = Qwen21LaunchConfig(
            model_dir=str(model_dir),
            qwen21_dir=str(qwen21_dir),
            dit_path=str(dit_path),
            loras=[(str(p), float(s)) for p, s in (loras or []) if p],
            lora_mode=lora_mode if lora_mode in ("merge", "side") else "merge",
            max_resident_blocks=int(max_resident_blocks),
            prompt_cache=bool(prompt_cache),
        )
        request: Dict[str, Any] = {
            "prompt": str(prompt),
            "out": str(out_path),
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "tiled_vae": int(tiled_vae),
            "lora_scale": float(lora_scale),
        }
        refs = [str(r) for r in (ref_images or []) if r]
        for idx, rp in enumerate(refs[:4], start=1):
            request[f"ref_image_{idx}"] = rp
        if mask_path:
            request["mask"] = str(mask_path)
            request["mask_blur"] = int(mask_blur)

        def _run_qwen21_oneshot() -> Dict[str, Any]:
            argv = [
                str(exe),
                "--model", "qwen21",
                "--prompt", str(prompt),
                "--output", str(out_path),
                "--width", str(int(width)),
                "--height", str(int(height)),
                "--seed", str(int(seed)),
            ] + launch.argv()[2:]  # skip redundant ["--model", "qwen21"]
            for ref in refs:
                argv += ["--ref-image", ref]
            if mask_path:
                argv += ["--mask", str(mask_path), "--mask-blur", str(int(mask_blur))]
            if tiled_vae == 1:
                argv.append("--tiled-vae")
            elif tiled_vae == 0:
                argv.append("--no-tiled-vae")

            log(f"running Qwen-Image-2.1-Turbo (oneshot fallback): {' '.join(argv)}")
            t0 = time.time()
            try:
                completed = subprocess.run(
                    argv,
                    cwd=str(PLUGIN_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    **_windows_no_window(),
                )
            except subprocess.TimeoutExpired as exc:
                raise FastKreaError(f"Qwen-Image-2.1 timed out after {timeout:.0f}s") from exc

            elapsed = time.time() - t0
            if ECHO_LOG and completed.stdout:
                for line in completed.stdout.splitlines()[-40:]:
                    log(line)
            if completed.returncode != 0:
                tail = "\n".join((completed.stdout or "").splitlines()[-20:])
                raise FastKreaError(f"Qwen-Image-2.1 exited with code {completed.returncode}\n{tail}")
            if not os.path.isfile(out_path):
                raise FastKreaError(f"Qwen-Image-2.1 did not produce {out_path!r}")
            return {
                "ok": True,
                "out": out_path,
                "width": int(width),
                "height": int(height),
                "elapsed_s": elapsed,
                "mode": "qwen21_i2i_oneshot" if refs else "qwen21_t2i_oneshot",
            }

        with self._lock:
            key = (str(exe), launch.key())
            if self._proc is None or not self._proc.alive or self._key != key:
                self._stop_locked()
                proc = ServeProcess(exe, launch)  # type: ignore[arg-type]
                try:
                    proc.start()
                    proc.wait_ready()
                except FastKreaError as exc:
                    proc.stop()
                    if not allow_oneshot_fallback:
                        raise
                    log(f"could not start resident Qwen-Image-2.1 engine ({exc}); using one-shot CLI")
                    return _run_qwen21_oneshot()
                self._proc = proc
                self._key = key

            t0 = time.time()
            try:
                reply = self._proc.request(request, timeout=timeout, on_progress=on_progress)
            except FastKreaError as exc:
                log(f"resident Qwen-Image-2.1 request failed: {exc}")
                self._stop_locked()
                if not allow_oneshot_fallback:
                    raise
                return _run_qwen21_oneshot()

            if not reply.get("ok"):
                raise FastKreaError(str(reply.get("error", "unknown Qwen-Image-2.1 engine error")))
            reply["elapsed_s"] = time.time() - t0
            reply.setdefault("mode", "qwen21_i2i_serve" if refs else "qwen21_t2i_serve")
            return reply

    def generate_moss(
        self,
        prompt: str,
        out_path: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 30,
        cfg: float = 3.0,
        seed: int = 42,
        neg_prompt: str = "",
        moss_dir: str = "",
        fp8_dit: bool = True,
        fp8_attn: bool = True,
        prompt_cache: bool = True,
        uncond_skip_layers: str = "22",
        slg_layers: str = "",
        slg_scale: float = 0.0,
        exe_hint: str = "",
        timeout: float = REQUEST_TIMEOUT,
        on_progress: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Runs MOSS-Image-SFT via persistent ``--model moss --serve`` process."""
        exe = find_executable(exe_hint)
        if exe is None:
            raise FastKreaError(
                "Could not find the 'fast-krea' executable. Build it (cmake --build build) "
                "or pass its path in the 'executable' widget / FK_EXE env var."
            )
        model_dir = str(Path(moss_dir).resolve().parent) if moss_dir else str(PLUGIN_DIR / "models")
        launch = MossLaunchConfig(
            model_dir=model_dir,
            moss_dir=str(Path(moss_dir).resolve()) if moss_dir else "",
            fp8_dit=bool(fp8_dit),
            fp8_attn=bool(fp8_attn),
            prompt_cache=bool(prompt_cache),
        )
        request: Dict[str, Any] = {
            "prompt": str(prompt),
            "neg_prompt": str(neg_prompt or ""),
            "out": str(out_path),
            "width": int(width),
            "height": int(height),
            "steps": int(steps),
            "cfg": float(cfg),
            "seed": int(seed),
            "fp8_attn": bool(fp8_attn),
            "uncond_skip_layers": str(uncond_skip_layers),
            "slg_layers": str(slg_layers),
            "slg_scale": float(slg_scale),
        }
        with self._lock:
            key = (str(exe), launch.key())
            if self._proc is None or not self._proc.alive or self._key != key:
                self._stop_locked()
                proc = ServeProcess(exe, launch)  # type: ignore[arg-type]
                try:
                    proc.start()
                    proc.wait_ready()
                except FastKreaError:
                    proc.stop()
                    raise
                self._proc = proc
                self._key = key

            t0 = time.time()
            try:
                reply = self._proc.request(request, timeout=timeout, on_progress=on_progress)
            except FastKreaError:
                self._stop_locked()
                raise

            if not reply.get("ok"):
                raise FastKreaError(str(reply.get("error", "unknown MOSS engine error")))
            reply["elapsed_s"] = time.time() - t0
            reply.setdefault("mode", "moss_t2i_serve")
            return reply

    @property
    def ready_info(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._proc.ready_info) if self._proc else {}

    # -- internals ---------------------------------------------------------
    def _stop_locked(self) -> None:
        if self._proc is not None:
            self._proc.stop()
        self._proc = None
        self._key = None

    def _idle_watchdog(self) -> None:
        while True:
            time.sleep(5.0)
            if IDLE_TIMEOUT <= 0:
                continue
            with self._lock:
                if self._proc is None or not self._proc.alive:
                    continue
                if time.time() - self._proc.last_used > IDLE_TIMEOUT:
                    log(f"releasing VRAM after {IDLE_TIMEOUT:.0f}s idle")
                    self._stop_locked()


ENGINE = EngineManager()

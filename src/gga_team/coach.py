"""Background async planner, rule discovery, structured VLM planning, and sandboxed controller runner."""
from __future__ import annotations

import ast
import json
import math
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from gga.protocol import Action

from .memory import EpisodeMemory
from .perception import Perception
from .server_client import LocalLLMClient

_MAX_RANGE_ITEMS = 20_000


def _safe_range(*args: Any) -> range:
    r = range(*args)
    if len(r) > _MAX_RANGE_ITEMS:
        raise SandboxedControllerError(f"range() size {len(r)} exceeds sandbox limit {_MAX_RANGE_ITEMS}")
    return r


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": _safe_range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

_FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
)

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__class__",
        "__subclasses__",
        "__globals__",
        "__gga_tick",
        "open",
        "exec",
        "eval",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "type",
        "object",
        "super",
        "breakpoint",
        "memoryview",
        "bytearray",
        "BaseException",
    }
)


class SandboxedControllerError(RuntimeError):
    """Raised when a generated controller violates sandbox rules or fails at runtime."""


class _SandboxTimeout(BaseException):
    """Non-Exception interrupt raised by AST tick guard (cannot be caught by `except Exception`)."""


class _LoopGuardTransformer(ast.NodeTransformer):
    """Injects `__gga_tick()` into every loop and function entry and narrows bare `except:`."""

    @staticmethod
    def _tick_stmt() -> ast.stmt:
        return ast.Expr(value=ast.Call(func=ast.Name(id="__gga_tick", ctx=ast.Load()), args=[], keywords=[]))

    def visit_For(self, node: ast.For) -> ast.AST:  # noqa: N802
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:  # noqa: N802
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:  # noqa: N802
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:  # noqa: N802
        self.generic_visit(node)
        if node.type is None:
            # Narrow bare `except:` to `except Exception:` so `_SandboxTimeout` always escapes
            node.type = ast.Name(id="Exception", ctx=ast.Load())
        return node


class SandboxedController:
    """Compiles and runs a restricted `decide(state) -> dict | None` Python controller."""

    def __init__(
        self,
        source: str,
        timeout_ms: float = 25.0,
        max_errors: int = 3,
        max_ticks: int = 10_000,
    ) -> None:
        self.source = source
        self.timeout_s = max(0.002, float(timeout_ms) / 1000.0)
        self.max_errors = max(1, int(max_errors))
        self.max_ticks = max(100, int(max_ticks))
        self.error_count = 0
        self.disabled = False
        self._namespace: dict[str, Any] = {}
        self._fn: Callable[[dict[str, Any]], Any] = self._compile(source)

    @classmethod
    def _validate_ast(cls, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, _FORBIDDEN_AST_NODES):
                raise SandboxedControllerError(f"Disallowed syntax: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
                raise SandboxedControllerError(f"Disallowed identifier: {node.id}")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise SandboxedControllerError(f"Disallowed dunder attribute: {node.attr}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    if abs(node.right.value) > 100:
                        raise SandboxedControllerError("Exponent exceeds sandbox safety limit")

    def _compile(self, source: str) -> Callable[[dict[str, Any]], Any]:
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise SandboxedControllerError(f"Syntax error in controller: {exc}") from exc
        self._validate_ast(tree)
        guarded = _LoopGuardTransformer().visit(tree)
        ast.fix_missing_locations(guarded)

        namespace: dict[str, Any] = {
            "__builtins__": dict(_SAFE_BUILTINS),
            "math": math,
            "__gga_tick": lambda: None,
        }
        code = compile(guarded, "<gga_coach_controller>", "exec")
        exec(code, namespace, namespace)  # noqa: S102 - restricted AST + builtins sandbox
        fn = namespace.get("decide")
        if not callable(fn):
            raise SandboxedControllerError("Controller source must define callable decide(state)")
        self._namespace = namespace
        return fn

    def decide(self, state: dict[str, Any]) -> Action | None:
        """Run `decide(state)` under AST tick budget + strict wall timeout, leaving no zombie threads."""
        if self.disabled:
            return None

        deadline = time.monotonic() + self.timeout_s
        ticks = 0
        max_ticks = self.max_ticks

        def _tick() -> None:
            nonlocal ticks
            ticks += 1
            if ticks > max_ticks or time.monotonic() > deadline:
                raise _SandboxTimeout("Controller exceeded tick/time budget")

        self._namespace["__gga_tick"] = _tick
        q: queue.Queue[tuple[Any, BaseException | None]] = queue.Queue(maxsize=1)

        def _run() -> None:
            try:
                q.put((self._fn(dict(state)), None))
            except BaseException as exc:  # noqa: BLE001
                q.put((None, exc))

        worker = threading.Thread(target=_run, name="gga-controller", daemon=True)
        worker.start()
        try:
            raw, exc = q.get(timeout=self.timeout_s + 0.005)
        except queue.Empty:
            self._record_error()
            return None

        worker.join(timeout=0.01)

        if exc is not None:
            self._record_error()
            return None

        if raw is None:
            return None
        if isinstance(raw, Action):
            return raw
        if isinstance(raw, dict) and isinstance(raw.get("tool"), str):
            params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
            meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
            return Action(tool=raw["tool"], params=params, meta={**meta, "source": "coach_controller"})
        return None

    def _record_error(self) -> None:
        self.error_count += 1
        if self.error_count >= self.max_errors:
            self.disabled = True


@dataclass
class CoachConfig:
    enabled: bool = True
    plan_interval_steps: int = 20
    controller_timeout_ms: float = 25.0
    max_controller_errors: int = 3


@dataclass(slots=True)
class CoachPlan:
    phase: str = "unknown"
    strategy: str = ""
    menu_click: tuple[int, int] | None = None
    restart_key: str | None = None
    controller_code: str | None = None
    note: str = ""


def parse_coach_response(raw_text: str) -> CoachPlan:
    """Parse structured JSON (or fallback plain text) emitted by a Coach VLM."""
    text = (raw_text or "").strip()
    if not text:
        return CoachPlan()

    # Extract JSON block if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            phase = str(data.get("phase") or "unknown").lower()
            if phase not in ("menu", "playing", "dead", "victory", "unknown"):
                phase = "unknown"
            strategy = str(data.get("strategy") or "").strip()[:300]
            menu_click: tuple[int, int] | None = None
            mc = data.get("menu_click")
            if isinstance(mc, (list, tuple)) and len(mc) == 2:
                try:
                    menu_click = (int(round(float(mc[0]))), int(round(float(mc[1]))))
                except (TypeError, ValueError):
                    menu_click = None
            restart_key = data.get("restart_key")
            if not isinstance(restart_key, str) or not restart_key.strip():
                restart_key = None
            else:
                restart_key = restart_key.strip()
            ctrl_code = data.get("controller_code")
            if isinstance(ctrl_code, str) and ctrl_code.strip():
                ctrl_code = re.sub(
                    r"^```(?:python)?\s*|\s*```$",
                    "",
                    ctrl_code.strip(),
                    flags=re.IGNORECASE | re.DOTALL,
                ).strip()
            else:
                ctrl_code = None
            note = strategy or f"phase={phase}"
            return CoachPlan(
                phase=phase,
                strategy=strategy,
                menu_click=menu_click,
                restart_key=restart_key,
                controller_code=ctrl_code,
                note=note[:300],
            )

    return CoachPlan(strategy=text[:300], note=text[:300])


def discover_rules_from_info(info: dict[str, Any]) -> dict[str, Any]:
    """Parse obs.info description/controls into structured opening, movement, and restart hints."""
    controls = str(info.get("controls", "") or "")
    description = str(info.get("description", "") or "")
    combined = f"{description}\n{controls}"
    low = combined.lower()

    openers: list[dict[str, Any]] = []
    if re.search(r"click\s+play", low):
        openers.append({"tool": "click_button"})
    if "press space" in low:
        openers.append({"tool": "press_key", "key": "Space"})
    if "press any key" in low or "press enter" in low:
        openers.append({"tool": "press_key", "key": "Enter"})
    if not openers:
        openers = [
            {"tool": "press_key", "key": "Space"},
            {"tool": "press_key", "key": "Enter"},
            {"tool": "click_button"},
        ]

    movement_keys: list[str] = []
    if "arrow" in low:
        movement_keys = ["ArrowRight", "ArrowUp", "ArrowDown", "ArrowLeft"]
    elif "wasd" in low:
        movement_keys = ["d", "w", "s", "a"]
    else:
        movement_keys = ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"]

    uses_mouse_aim = any(p in low for p in ("mouse to aim", "left-click", "right-click", "click a block"))
    restart_key: str | None = None
    m = re.search(r"press\s+['\"]?([a-zA-Z0-9]|space|enter)['\"]?\s+to\s+(?:restart|play again)", low)
    if m:
        token = m.group(1)
        restart_key = "Space" if token == "space" else "Enter" if token == "enter" else token.lower()

    return {
        "openers": openers,
        "movement_keys": movement_keys,
        "uses_mouse_aim": uses_mouse_aim,
        "restart_key": restart_key,
    }


class Coach:
    """Asynchronous background strategist that discovers game rules and updates controllers."""

    def __init__(
        self,
        config: CoachConfig | None = None,
        client: LocalLLMClient | None = None,
    ) -> None:
        self.config = config or CoachConfig()
        self.client = client
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._generation = 0
        self._last_scheduled_step = -999
        self._controller: SandboxedController | None = None
        self._latest_notes: list[str] = []
        self._latest_plan: CoachPlan | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def active_controller(self) -> SandboxedController | None:
        with self._lock:
            return self._controller

    def reset(self) -> None:
        """Stop any running background planner thread and discard episode controller."""
        with self._lock:
            self._generation += 1
            self._stop_event.set()
            old_thread = self._thread
            self._thread = None
            self._controller = None
            self._latest_notes.clear()
            self._latest_plan = None
            self._last_scheduled_step = -999
            self._stop_event = threading.Event()

        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=0.05)

    def install_controller(self, source: str, *, generation: int | None = None) -> bool:
        """Compile and install a sandboxed controller if its generation is still current."""
        controller = SandboxedController(
            source,
            timeout_ms=self.config.controller_timeout_ms,
            max_errors=self.config.max_controller_errors,
        )
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            self._controller = controller
            return True

    def query_controller(self, state: dict[str, Any]) -> Action | None:
        """Execute active sandboxed controller if installed and healthy."""
        with self._lock:
            controller = self._controller
        if controller is None or controller.disabled:
            return None
        return controller.decide(state)

    def sync_to_memory(self, memory: EpisodeMemory) -> None:
        """Flush newly produced background plans and notes into episodic memory."""
        with self._lock:
            notes = list(self._latest_notes)
            self._latest_notes.clear()
            plan = self._latest_plan
            self._latest_plan = None

        for note in notes:
            memory.add_coach_note(note)

        if plan is not None:
            memory.coach_phase = plan.phase
            if plan.strategy:
                memory.coach_strategy = plan.strategy
            memory.coach_menu_click = plan.menu_click
            if plan.restart_key:
                memory.discovered_rules["restart_key"] = plan.restart_key
            if plan.note:
                memory.add_coach_note(plan.note)

    def maybe_schedule(
        self,
        obs: Any,
        memory: EpisodeMemory,
        *,
        custom_task: Callable[[threading.Event], str | None] | None = None,
        force: bool = False,
    ) -> bool:
        """Schedule a non-blocking background planning pass when due."""
        # Synchronous fast rule discovery on step 1 so opening sequence has immediate hints
        info = getattr(obs, "info", None) or {}
        if not memory.discovered_rules and info:
            memory.discovered_rules = discover_rules_from_info(info)

        if not self.config.enabled:
            return False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            due = (memory.step_count - self._last_scheduled_step) >= self.config.plan_interval_steps
            if custom_task is None and not force and not due:
                return False
            self._last_scheduled_step = memory.step_count
            gen = self._generation
            stop_event = self._stop_event

            use_vision = bool(self.client and self.client.enabled)
            strip_jpeg = b""
            if use_vision:
                hist = list(getattr(obs, "history", None) or []) + list(getattr(obs, "frames", None) or [])
                strip_jpeg = Perception.make_history_strip(hist, getattr(obs, "image", b"") or b"")

            snapshot = {
                "info": {k: info.get(k) for k in ("title", "genre", "description", "controls", "width", "height")},
                "memory": memory.summary(),
                "strip_jpeg": strip_jpeg,
            }

            def _worker() -> None:
                try:
                    if stop_event.is_set():
                        return
                    if custom_task is not None:
                        note = custom_task(stop_event)
                        if note and not stop_event.is_set():
                            with self._lock:
                                if gen == self._generation:
                                    self._latest_notes.append(note)
                        return

                    plan = self._plan_once(snapshot, stop_event)
                    if plan is None or stop_event.is_set():
                        return
                    if plan.controller_code:
                        try:
                            self.install_controller(plan.controller_code, generation=gen)
                        except SandboxedControllerError:
                            pass
                    with self._lock:
                        if gen == self._generation:
                            self._latest_plan = plan
                except Exception:  # noqa: BLE001 - background planner never crashes main agent
                    return

            self._thread = threading.Thread(target=_worker, name=f"gga-coach-g{gen}", daemon=True)
            self._thread.start()
            return True

    def _plan_once(self, snapshot: dict[str, Any], stop_event: threading.Event) -> CoachPlan | None:
        """Run one background planning iteration (structured VLM if enabled, else heuristic)."""
        if stop_event.is_set():
            return None
        info = snapshot["info"]
        mem = snapshot["memory"]

        if self.client is not None and self.client.enabled:
            messages = self.client.build_messages(
                system_prompt=(
                    "You are the background Coach for a Generalist Gaming Agent. "
                    "Analyze the multi-frame strip (left=oldest, right=current) and telemetry, "
                    "then reply ONLY with JSON:\n"
                    '{"phase": "menu|playing|dead|victory", '
                    '"strategy": "<1-2 concise actionable sentences>", '
                    '"menu_click": [x, y] or null, '
                    '"restart_key": "<key>" or null, '
                    '"controller_code": "<optional pure-python def decide(state): ...>" or null}'
                ),
                user_prompt=(
                    f"Game info: {json.dumps(info)}\n"
                    f"Episode telemetry: {json.dumps(mem)}\n"
                    "Identify the current phase, exact menu/retry button coordinates if in a menu, "
                    "and best immediate tactic."
                ),
                image_jpeg=snapshot["strip_jpeg"] or None,
            )
            reply = self.client.chat_completion_sync(messages, timeout_s=3.5)
            if reply and not stop_event.is_set():
                return parse_coach_response(reply)

        rules = discover_rules_from_info(info)
        keys = ", ".join(rules["movement_keys"])
        note = (
            f"step={mem['step_count']} mode={mem['game_mode']} "
            f"keys=[{keys}] mouse_aim={rules['uses_mouse_aim']} t={time.monotonic():.1f}"
        )
        return CoachPlan(
            phase="playing" if mem.get("menu_exited") else "menu",
            strategy=note,
            restart_key=rules.get("restart_key"),
            note=note,
        )

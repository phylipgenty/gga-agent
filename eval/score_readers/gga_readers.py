"""Local-only gga.state.Reader definitions for scoring published sample games offline.

These readers are strictly for local evaluation in `eval/run_local_suite.py` and are
NEVER imported by `src/gga_team/` (the agent stays 100% generalist and pixel-driven).
"""
from __future__ import annotations

from gga.state import Hook, Reader, reader_js

OFF_LINE_READER = Reader(
    game="off_line",
    hooks=(
        Hook(
            path="Racing/off-line/web_build/src/js/script.js",
            sha256="9a5bdb2ef5087c8f4d6561299d996147952642ac4634053018e41733282cce30",
            append=reader_js(
                "if (typeof gameScene === 'undefined' || !gameScene) {"
                "  return {state: 'loading', value: 0};"
                "}"
                "const val = Math.floor(Number(typeof score === 'number' ? score : 0) / 10);"
                "if (gameScene.visible) {"
                "  return {state: 'playing', value: val};"
                "}"
                "return {state: 'menu', value: val};"
            ),
        ),
    ),
    aggregation="max",
    note="Local reader for Off Line: Math.floor(score / 10) while gameScene is visible.",
)

BLARGLIKE_READER = Reader(
    game="blarglike",
    hooks=(
        Hook(
            path="Adventure/blarglike/web_build/html5game/Blarglike.js",
            sha256="99b7a2a6ed3fca7d63fd2b5b0fc235f1ffc8fa9362e118f80bc230706bd15a17",
            append=reader_js(
                "if (typeof global === 'undefined' || !global) {"
                "  return {state: 'loading', value: 0};"
                "}"
                "const fl = Number(global.gmlplayer_floor || 0);"
                "const hp = Number(global.gmlplayer_health || 0);"
                "const sc = Number(global.gmlplayer_score || 0);"
                "if (!Number.isFinite(fl) || fl <= 0) {"
                "  return {state: 'menu', value: 0};"
                "}"
                "if (Number.isFinite(hp) && hp <= 0) {"
                "  return {state: 'terminal', value: Number.isFinite(sc) ? sc : 0};"
                "}"
                "return {state: 'playing', value: Number.isFinite(sc) ? sc : 0};"
            ),
        ),
    ),
    aggregation="max",
    note="Local reader for Blarglike: global.gmlplayer_score (floor * nutrients).",
)

ASTEROID_CAPITALIST_READER = Reader(
    game="asteroid_capitalist",
    hooks=(
        Hook(
            path="Action/asteroid-capitalist/web_build/dist/app.js",
            sha256="9e2953a511d63e12c5d0171b58750d8dce6f6f8660d184d558fbcfb80057fefb",
            replace=(
                (
                    "var x={score:0};",
                    "var x={score:0};globalThis.__ggaLocalAsteroid={state:'menu',scoreObj:x};",
                ),
                (
                    "const A={__constructor:function(){x.score=0,",
                    "const A={__constructor:function(){x.score=0,globalThis.__ggaLocalAsteroid.state='playing',",
                ),
                (
                    "t.emitGlobal(N.GAME.ENDED)",
                    "(globalThis.__ggaLocalAsteroid.state='terminal',t.emitGlobal(N.GAME.ENDED))",
                ),
            ),
            append=reader_js(
                "const st = globalThis.__ggaLocalAsteroid;"
                "if (!st || !st.scoreObj) return {state: 'loading', value: 0};"
                "const val = Number(st.scoreObj.score || 0);"
                "return {state: st.state || 'menu', value: Number.isFinite(val) ? val : 0};"
            ),
        ),
    ),
    aggregation="max",
    note="Local reader for Asteroid Capitalist: dollars earned (x.score).",
)

LOCAL_GGA_READERS: dict[str, Reader] = {
    "off_line": OFF_LINE_READER,
    "blarglike": BLARGLIKE_READER,
    "asteroid_capitalist": ASTEROID_CAPITALIST_READER,
}


def install_local_readers() -> list[str]:
    """Register local Readers into gga.readers.READERS in-memory for local evaluation."""
    import sys
    import types

    import gga.readers

    if "gga.readers.pause" not in sys.modules:
        pause_mod = types.ModuleType("gga.readers.pause")
        pause_mod.without_pause = lambda reader: reader  # type: ignore[attr-defined]
        pause_mod.pause_input_script = lambda game_id: None  # type: ignore[attr-defined]
        sys.modules["gga.readers.pause"] = pause_mod

    installed: list[str] = []
    for game_id, reader in LOCAL_GGA_READERS.items():
        if game_id not in gga.readers.READERS:
            gga.readers.READERS[game_id] = reader
            installed.append(game_id)
    return installed

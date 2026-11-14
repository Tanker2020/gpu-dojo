"""Learning tracks: one directory of puzzles per language.

`puzzles/` is the CUDA track and nothing about it moves. The other tracks live in sibling directories
(`puzzles_triton/`, `puzzles_metal/`) and may be empty ("coming soon"). A track gives:

  dir        where its puzzles are (one folder per puzzle: meta.json, lesson.md, starter.<ext>, solution.<ext>)
  language   id in the system detector (checker/system.py) and, later, in arena_engine/languages.py
  ext        file extension of the puzzle code
  runner     key of the runner that judges it (checker/runner.py RUNNERS); a track without a runner cannot judge yet

Saved code: CUDA keeps `workspace/<id>.cu`; every other track saves to `workspace/<track>/<id>.<ext>`.
Progress: CUDA keeps its plain keys in `workspace/progress.json`; another track's keys are `<track>/<id>`.
Environment overrides PZ_PUZZLES_<TRACK> (a directory) exist so tests can use a scratch catalogue.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Language facts the UI and the detector share. Display strings for the UI live in web/config.js.
LANGUAGES = {
    "cuda": {"name": "CUDA C++", "ext": "cu", "editor_mode": "text/x-c++src"},
    "triton": {"name": "Triton (Python)", "ext": "py", "editor_mode": "python"},
    "metal": {"name": "Metal (MSL)", "ext": "metal", "editor_mode": "text/x-c++src"},
}

_DIRS = {"cuda": "puzzles", "triton": "puzzles_triton", "metal": "puzzles_metal"}

TRACKS: dict[str, dict] = {}
for _id, _dirname in _DIRS.items():
    _lang = LANGUAGES[_id]
    TRACKS[_id] = {
        "id": _id,
        "dir": Path(os.environ.get(f"PZ_PUZZLES_{_id.upper()}") or ROOT / _dirname),
        "language": _id,
        "ext": _lang["ext"],
        "editor_mode": _lang["editor_mode"],
        "runner": _id,
    }
TRACK_IDS = list(TRACKS)
DEFAULT_TRACK = "cuda"


def get_track(track: str | None) -> dict:
    t = TRACKS.get(track or DEFAULT_TRACK)
    if t is None:
        raise KeyError(track)
    return t

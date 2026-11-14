"""Lesson lint, glossary and measurement data tests (no GPU needed)."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checker"))
sys.path.insert(0, str(ROOT / "learning" / "measure"))
import cache_model  # noqa: E402
import lint  # noqa: E402

GOOD = """# Puzzle 99: Demo

## What you will be able to do

Add numbers.

## See it

A **thread** adds numbers.

```viz
{"type": "thread-grid", "threads": 4, "blockSize": 4}
```

## The idea

One idea.

## The code you need

Code.

## Your task

Do it.

## Common mistakes

- First.
- Second.
"""


def lesson(md, meta=None, data=None):
    d = Path(tempfile.mkdtemp(prefix="pz_lint_test_")) / "p99_demo"
    d.mkdir()
    (d / "lesson.md").write_text(md)
    (d / "meta.json").write_text(json.dumps({"title": "x", "number": 99, "standard": 2, **(meta or {})}))
    if data is not None:
        (d / "data.json").write_text(json.dumps({"measurements": data}))
    return d


def errors(md, **kw):
    return lint.lint_lesson(lesson(md, **kw), lint.load_glossary(), lint.known_viz_types())["errors"]


class Lint(unittest.TestCase):
    def test_good_lesson_is_clean(self):
        self.assertEqual(errors(GOOD), [])

    def test_banned_word_and_missing_section(self):
        e = errors(GOOD.replace("Add numbers.", "Simply add numbers.").replace("## Your task\n\nDo it.\n\n", ""))
        self.assertTrue(any("banned word" in x for x in e))
        self.assertTrue(any('missing section "Your task"' in x for x in e))

    def test_needs_visual_and_valid_json(self):
        self.assertTrue(any("no interactive visual" in x for x in errors(GOOD.replace("```viz", "```text"))))
        self.assertTrue(any("not valid JSON" in x for x in errors(GOOD.replace('"threads": 4', '"threads": '))))
        self.assertTrue(any("is not a component" in x for x in errors(GOOD.replace("thread-grid", "nope"))))

    def test_word_limit(self):
        self.assertTrue(any("words" in x for x in errors(GOOD.replace("One idea.", "word " * 700))))

    def test_glossary(self):
        self.assertTrue(any("first use" in x for x in errors(GOOD.replace("A **thread** adds", "A thread adds"))))
        self.assertTrue(any("not in learning/glossary.json" in x for x in errors(GOOD.replace("One idea.", "See [[nonsense term]]."))))

    def test_measured_values(self):
        data = {"t": {"series": [{"key": "a", "value": 2.0}]}}
        self.assertEqual(errors(GOOD.replace("One idea.", "It took {{t.series.a.value : 1}} units."), data=data), [])
        self.assertTrue(any("not a number" in x for x in errors(GOOD.replace("One idea.", "It took {{t.series.b.value}}."), data=data)))
        self.assertTrue(any("typed in the text" in x for x in errors(GOOD.replace("One idea.", "It took 5 ms."), data=data)))

    def test_common_mistakes_count(self):
        self.assertTrue(any("Common mistakes" in x for x in errors(GOOD.replace("- Second.\n", ""))))

    def test_only_standard_2_fails(self):
        d = lesson("# Old\n\nSimply old.\n", meta={"standard": 1})
        out = []
        rc = lint.run(lambda: [{"id": d.name}], d.parent, [], False, out=out.append)
        self.assertEqual(rc, 0)
        self.assertTrue(any("info" in l for l in out))


class PilotLessons(unittest.TestCase):
    def test_pilot_lessons_pass(self):
        g, v = lint.load_glossary(), lint.known_viz_types()
        for pid in ("p01_map", "p08_shared_reverse", "p16_matmul_tiled", "../puzzles_triton/t01_map", "../puzzles_triton/t02_zip", "../puzzles_triton/t03_masks"):
            r = lint.lint_lesson(ROOT / "puzzles" / pid, g, v)
            self.assertEqual(r["standard"], 2, pid)
            self.assertEqual(r["errors"], [], pid)

    def test_glossary_entries_are_one_sentence(self):
        for term, e in lint.load_glossary().items():
            self.assertTrue(e["def"].endswith("."), term)
            self.assertEqual(e["def"].count(". "), 0, term)

    def test_stored_cache_simulation_matches_model(self):
        d = json.loads((ROOT / "puzzles" / "p16_matmul_tiled" / "data.json").read_text())["measurements"]["cache_sim"]
        self.assertTrue(d["simulated"])
        for lines, row in d["by_cache_lines"].items():
            for mode in ("naive", "tiled"):
                self.assertEqual(row[mode], cache_model.run(8, 4, 4, int(lines), mode))

    def test_measurements_say_what_where_when(self):
        for pid, pdir in lint_standard2_dirs():
            for key, m in json.loads((pdir / "data.json").read_text())["measurements"].items():
                self.assertIn("what", m, (pid, key))
                self.assertIn("source", m, (pid, key))
                if not m.get("simulated") and not m.get("computed"):
                    self.assertTrue(m.get("machine", {}).get("gpu") and m["machine"].get("date"), (pid, key))


    def test_quoted_tool_messages_come_from_real_runs(self):
        """A message quoted in a lesson (a failed test, a sanitizer report) must appear in the lesson's data.json, which pz.py check filled in."""
        def strings(o):
            if isinstance(o, str):
                yield o
            elif isinstance(o, dict):
                for v in o.values():
                    yield from strings(v)
            elif isinstance(o, list):
                for v in o:
                    yield from strings(v)
        for pid, pdir in lint_standard2_dirs():
            f = pdir / "data.json"
            if not f.exists() or "checks" not in json.loads(f.read_text())["measurements"]:
                continue
            blob = "\n".join(strings(json.loads(f.read_text())))
            prose = re.sub(r"```.*?```", "", (pdir / "lesson.md").read_text(), flags=re.S)
            for q in re.findall(r'"([^"\n]{12,})"', prose):
                if any(m in q for m in ("expected", "Invalid", "hazard", "Out-of-bounds", "wrote after", "cudaError")):
                    pat = re.sub(r"RAW|WAR", "@@", re.escape(q)).replace("@@", "(?:RAW|WAR)") if "hazard" in q else re.escape(q)
                    self.assertTrue(re.search(pat, blob), (pid, q))


def lint_standard2_dirs():
    """(id, directory) of every standard-2 lesson with data.json, in the CUDA and the Triton track."""
    return [(d.name, d) for top in ("puzzles", "puzzles_triton") for d in sorted((ROOT / top).iterdir())
            if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text()).get("standard", 1) >= 2 and (d / "data.json").exists()]


def lint_standard2_ids():
    return [d.name for d in sorted((ROOT / "puzzles").iterdir()) if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text()).get("standard", 1) >= 2 and (d / "data.json").exists()]


if __name__ == "__main__":
    unittest.main()

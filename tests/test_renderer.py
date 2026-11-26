"""The reply renderer is JavaScript; these cases run it for real.

A box drawing is rebuilt as cards, and the renderer has to tell its shapes
apart: two swimmers in columns, a decision that forks and merges, and a ruler
table with a header row and equal columns, which must stay monospaced. Checking
that by eye in a browser is how the table once came out as swimlanes, so the
samples live here instead. The module under test is sliced out of
``agent/web/app.js`` at test time, so the samples cannot drift away from the
code they cover.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "agent" / "web" / "app.js"
NODE = shutil.which("node")

# The renderer is the part of app.js between its escape helper and the UI code.
START = "function escapeHtml("
END = "function renderFiles("

# Node reads the sample art as JSON on stdin and prints name -> HTML.
RUNNER = """
import { readFileSync } from "node:fs";
const { render } = await import(process.argv[2]);
const samples = JSON.parse(readFileSync(0, "utf8"));
const out = {};
for (const [name, source] of Object.entries(samples)) out[name] = render(source);
process.stdout.write(JSON.stringify(out));
"""


def fenced(art: str) -> str:
    return "```\n" + art.strip("\n") + "\n```"


# A header row of role boxes with the same columns beneath it joins them with
# pipe-and-arrow rows, so this is a swimlane.
SWIMLANE = """
+----------+   +----------+
| Customer |   | Agent    |
+----------+   +----------+
     |              |
     v              v
+----------+   +----------+
| Send     |   | Reply    |
+----------+   +----------+
     |              |
     v              v
+----------+   +----------+
| Confirm  |   | Close    |
+----------+   +----------+
"""

# Labels written "Role: step" name the lane without a header row.
PREFIXED_SWIMLANE = """
+--------------------+
| Customer: send     |
| request            |
+--------------------+
          |
          v
+--------------------+
| Agent: triage      |
| ticket             |
+--------------------+
          |
          v
+--------------------+
| Manager: approve   |
| refund             |
+--------------------+
          |
          v
+--------------------+
| Customer: confirm  |
+--------------------+
"""

# One box forks into two and merges again: the row of side-by-side boxes is a
# decision, not two steps.
BRANCH = """
        +-------------+
        |   Check     |
        +-------------+
              |
      +-------+-------+
      |               |
+-----v-----+   +-----v-----+
| Yes: send |   | No: hold  |
+-----------+   +-----------+
      |               |
      +-------+-------+
              |
        +-------------+
        |    Done     |
        +-------------+
"""

# The shape that regressed: a header row and equal columns, stacked on shared
# corners with no connector rows. It is a table, so it keeps its columns.
TABLE = """
+----------+----------+----------+
| Phase    | Owner    | Output   |
+----------+----------+----------+
| Plan     | Agent    | Spec     |
+----------+----------+----------+
| Build    | Team     | Code     |
+----------+----------+----------+
| Ship     | Team     | Release  |
+----------+----------+----------+
"""

# Loose art (no fence) still has to come out monospaced, not reflowed as prose.
LOOSE_TABLE = TABLE.strip("\n")

# A plain chain of boxes is joined by connectors and still becomes arrows.
CHAIN = """
+-------+
| Start |
+-------+
    |
    v
+-------+
| Work  |
+-------+
    |
    v
+-------+
| End   |
+-------+
"""


@unittest.skipUnless(NODE, "node is not installed: the renderer is checked with it")
class RendererSampleTests(unittest.TestCase):
    """Sample art through the real renderer, read back as its HTML."""

    @classmethod
    def setUpClass(cls) -> None:
        source = APP.read_text(encoding="utf-8")
        start = source.find(START)
        end = source.find(END, start + 1)
        if start == -1 or end == -1:
            raise RuntimeError(
                f"{APP} no longer defines the renderer between {START!r} and {END!r}"
            )
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        work = Path(cls.tmp.name)
        cls.module = work / "renderer.mjs"
        cls.module.write_text(
            source[start:end] + "\nexport { render };\n", encoding="utf-8"
        )
        cls.runner = work / "runner.mjs"
        cls.runner.write_text(RUNNER, encoding="utf-8")

    def render(self, **samples: str) -> dict[str, str]:
        """Renders each source through app.js and returns the HTML by name."""
        finished = subprocess.run(
            [NODE, str(self.runner), str(self.module)],
            input=json.dumps(samples),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        return json.loads(finished.stdout)

    def heads(self, html: str) -> list[str]:
        return re.findall(r'fc-lane-head">([^<]+)<', html)

    def test_swimlane_becomes_lane_columns(self) -> None:
        html = self.render(fenced=fenced(SWIMLANE))["fenced"]
        self.assertIn('<div class="flowchart lanes">', html)
        self.assertEqual(self.heads(html), ["Customer", "Agent"])
        self.assertNotIn('<pre class="diagram">', html)
        self.assertNotIn("<pre><code>", html)

    def test_prefixed_labels_name_the_lanes(self) -> None:
        html = self.render(fenced=fenced(PREFIXED_SWIMLANE))["fenced"]
        self.assertEqual(self.heads(html), ["Customer", "Agent", "Manager"])
        self.assertIn('<div class="flowchart lanes">', html)

    def test_branch_forks_and_merges(self) -> None:
        html = self.render(fenced=fenced(BRANCH))["fenced"]
        self.assertNotIn("flowchart lanes", html)
        self.assertEqual(html.count("fc-split"), 2)  # one fork above, one merge below
        self.assertEqual(html.count('class="fc-node"'), 4)  # Check, Yes, No, Done
        self.assertNotIn("<pre", html)

    def test_ruler_table_stays_monospaced(self) -> None:
        samples = {"fenced": fenced(TABLE), "loose": LOOSE_TABLE}
        for name, html in self.render(**samples).items():
            with self.subTest(sample=name):
                self.assertNotIn("flowchart lanes", html)
                self.assertNotIn("fc-split", html)
                self.assertNotIn('class="fc-node"', html)
                self.assertIn("Phase", html)
                self.assertIn("| Plan     | Agent    | Spec     |", html)
                marker = '<pre class="diagram">' if name == "loose" else "<pre><code>"
                self.assertIn(marker, html)

    def test_connector_chain_is_still_arrows(self) -> None:
        html = self.render(fenced=fenced(CHAIN))["fenced"]
        self.assertEqual(html.count('class="fc-node"'), 3)
        self.assertEqual(html.count("fc-arrow"), 2)  # one down arrow per gap
        self.assertNotIn("flowchart lanes", html)

"""The Windows wizard reads profiles through the same validated JSONC reader as the server."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class ConfigCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="basalt config cli ")
        self.path = Path(self.tmp.name) / "sample.profile.jsonc"

    def tearDown(self):
        self.tmp.cleanup()

    def run_reader(self) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "serve.config_cli", "--config", str(self.path)],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8")

    def test_reads_jsonc_and_emits_a_json_profile(self):
        self.path.write_text(r'''{
  "version": 2,
  "models": [{"model": "./model.basalt", "alias": "https://host/a//b,}/*text*/",}],
  "engine": {"spec": 2,},
  "server": {"port": 8080,},
}''', encoding="utf-8")
        result = self.run_reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["models"][0]["alias"], "https://host/a//b,}/*text*/")

    def test_syntax_errors_return_path_and_line_column_without_json_on_stdout(self):
        self.path.write_text('{\n  "version": 2,\n  "models": [,]\n}', encoding="utf-8")
        result = self.run_reader()
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn(str(self.path), result.stderr)
        self.assertRegex(result.stderr, r"line 3, column \d+")

    def test_v2_option_validation_runs_after_jsonc_parsing(self):
        self.path.write_text('{"version":2,"models":[{"model":"m.basalt"}],"server":{"spec":2,}}',
                             encoding="utf-8")
        result = self.run_reader()
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("server.spec: not a server option", result.stderr)


if __name__ == "__main__":
    unittest.main()

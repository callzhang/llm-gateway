import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "patch_vllm_json_separators.py"
spec = importlib.util.spec_from_file_location("patch_vllm_json_separators", SCRIPT)
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)

BACKEND = "class Backend:\n    def separators(self):\n" + patcher.STOCK + "        return separators\n"


def separators(source: str, *, compact: bool, spaced: bool):
    namespace: dict = {}
    exec(source, namespace)
    backend = namespace["Backend"]()
    backend.disable_any_whitespace = compact
    env = {patcher.MARKER: "1"} if spaced else {}
    with mock.patch.dict(os.environ, env, clear=True):
        return backend.separators()


class JsonSeparatorPatchTests(unittest.TestCase):
    def test_spaces_are_opt_in_and_only_apply_to_compact_output(self) -> None:
        patched = patcher.patch(BACKEND)
        self.assertEqual(separators(patched, compact=True, spaced=True), (", ", ": "))
        self.assertEqual(separators(patched, compact=True, spaced=False), (",", ":"))
        self.assertIsNone(separators(patched, compact=False, spaced=True))

    def test_second_run_and_other_vllm_versions_change_nothing(self) -> None:
        self.assertIsNone(patcher.patch(patcher.patch(BACKEND)))
        self.assertIsNone(patcher.patch("ctx = compile(any_whitespace=False)\n"))

    def test_patches_the_backend_beside_the_vllm_executable(self) -> None:
        with tempfile.TemporaryDirectory() as env:
            backend = Path(env, "lib/python3.12/site-packages/vllm/v1/structured_output/backend_xgrammar.py")
            backend.parent.mkdir(parents=True)
            backend.write_text(BACKEND, encoding="utf-8")
            backend.chmod(0o664)
            for _ in range(2):
                subprocess.run([sys.executable, str(SCRIPT), f"{env}/bin/vllm"], check=True, capture_output=True)
            self.assertEqual(backend.read_text(encoding="utf-8"), patcher.patch(BACKEND))
            self.assertEqual(backend.stat().st_mode & 0o777, 0o664)
            self.assertEqual(list(backend.parent.iterdir()), [backend])

    def test_launchers_with_compact_json_keep_the_spaces(self) -> None:
        for launcher in ROOT.glob("run_*.sh"):
            text = launcher.read_text(encoding="utf-8")
            if '"disable_any_whitespace":true' not in text:
                continue
            with self.subTest(launcher=launcher.name):
                self.assertIn("\nexport GATEWAY_JSON_SPACED_SEPARATORS=1\n", text)
                self.assertIn('scripts/patch_vllm_json_separators.py" "$VLLM_BIN"', text)


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check dry runs without trainer arguments or external services."""

import subprocess
from pathlib import Path


def test_empty_trainer_args(tmp_path: Path) -> None:
    script = Path(__file__).with_name("run.sh")
    cmd = ["bash", str(script), "--dry-run", "--base", str(tmp_path)]
    fresh = subprocess.check_output(cmd, env={"PY": "echo"}, text=True)
    assert f"examples.swe_tinker_free.prepare {tmp_path}\n" in fresh
    (tmp_path / "experiment.json").write_text("{}")
    prepared = subprocess.check_output(cmd, env={"PY": "echo"}, text=True)
    assert (
        prepared.splitlines()[-1]
        == f"-m examples.swe_tinker_free.train --base {tmp_path} --dry-run"
    )


def test_missing_author_prevents_training(tmp_path):
    script = Path(__file__).with_name("run.sh")
    for cli in ("codex", "claude"):
        result = subprocess.run(
            ["/bin/bash", str(script), "--author", cli, "--base", str(tmp_path)],
            env={"PATH": str(tmp_path), "PY": "false"},
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0 and cli in result.stderr


def test_failed_author_stops_trainer(tmp_path):
    script = Path(__file__).parents[1] / "run_with_author.sh"
    result = subprocess.run(
        [
            "bash",
            str(script),
            "-",
            "bash",
            "-c",
            "exit 23",
            "--",
            "sleep",
            "30",
        ],
        capture_output=True,
        text=True,
        timeout=6,
    )
    assert result.returncode == 23 and "Author failed" in result.stderr

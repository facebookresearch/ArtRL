# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""repro_9b.sh --dry-run: the rewriter choice, the B300 backend and the layout."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tmax/runbook/repro_9b.sh"


@pytest.fixture
def dry_run(tmp_path):
    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)

    tools = tmp_path / "tools"
    for name in ("codex", "codex-code-mode-host", "jq", "claude"):
        script(tools / name, "exit 0\n")
    # No user manager, and eight B300s unless the test says otherwise.
    script(tools / "systemctl", "exit 1\n")
    script(
        tools / "nvidia-smi",
        'case "$*" in *name*) for i in 0 1 2 3 4 5 6 7; do echo "${GPU_NAME:-NVIDIA B300 SXM6 AC}"; done ;;\n'
        '  *memory.total*) echo "${GPU_MEM_MIB:-275040}" ;;\n'
        "  *) seq 0 7 ;; esac\n",
    )
    script(tmp_path / "venv/bin/python", "exit 0\n")
    (tmp_path / "model").mkdir()
    (tmp_path / "model/config.json").write_text("{}\n")
    prepared = tmp_path / "prepared"
    (prepared / "sources").mkdir(parents=True)
    for name in ("manifest.json", "mix.jsonl"):
        (prepared / name).write_text("{}\n")
    (tmp_path / "tb21.jsonl").write_text("{}\n")
    home = tmp_path / "home"
    (home / ".config/daytona").mkdir(parents=True)
    (home / ".config/daytona/env").write_text("export DAYTONA_API_KEY=x\n")
    (home / ".codex").mkdir()
    (home / ".codex/auth.json").write_text(
        json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "t"}})
    )
    (home / ".codex/config.toml").write_text('model = "codex-test-model"\n')
    (home / ".claude").mkdir()
    (home / ".claude/.credentials.json").write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "t"}})
    )
    base_env = {
        "PATH": f"{tools}:{os.environ['PATH']}",
        "HOME": str(home),
    }

    def run(*args, **env):
        return subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--dry-run",
                "--root",
                str(tmp_path / "root"),
                "--venv",
                str(tmp_path / "venv"),
                "--model",
                str(tmp_path / "model"),
                "--ckpt-root",
                str(tmp_path / "ckpt"),
                "--prepared-dir",
                str(prepared),
                "--tb21",
                str(tmp_path / "tb21.jsonl"),
                "--profile",
                "pytest-repro",
                *args,
            ],
            env={**base_env, **env},
            text=True,
            capture_output=True,
        )

    return run


def test_codex_rewriter_needs_no_keys_and_writes_its_settings(dry_run):
    result = dry_run("--rewriter", "codex", "--trainer-gpus", "3")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    # Codex runs every tool call through the helper installed beside it.
    assert "/codex-code-mode-host -> " in out
    assert "MISSING" not in out + result.stderr
    assert "codex ChatGPT sign-in" in out
    for line in (
        "SWE_RETUNE_AGENT=codex",
        "EVOLVE_CODEX_MODEL=codex-test-model",
        "EVOLVE_CODEX_EXTRA_CONFIG=",
        "SWE_DP_SHARD=3",
        "SWE_NUM_GENERATORS=4",
        "SWE_ROLLOUT_CONCURRENCY=119",
        "SWE_GEN_BACKEND=vllm_native",
    ):
        assert f"| {line}\n" in out, line
    assert "starts trainer and loop detached" in out


def test_named_claude_rewriter_needs_its_key(dry_run):
    result = dry_run("--rewriter", "claude")
    assert result.returncode == 2
    assert "MISSING: ANTHROPIC_API_KEY" in result.stderr


def test_auto_prefers_the_key_then_claude_then_codex(dry_run, tmp_path):
    home = tmp_path / "home"
    # A key wins, and keeps the paper run's --bare wrapper.
    out = dry_run(ANTHROPIC_API_KEY="k").stdout
    assert "rewriter: claude (ANTHROPIC_API_KEY is set" in out
    assert "--bare" in out
    assert "| EVOLVE_CLAUDE_REFUSAL_ROUTE=0\n" in out
    # No key: the Claude Code sign-in, without --bare (it reads no sign-in).
    result = dry_run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "rewriter: claude-account" in result.stdout
    assert "--bare" not in result.stdout
    assert f"| EVOLVE_CLAUDE_ACCOUNT_HOME={home / '.claude'}\n" in result.stdout
    assert "| EVOLVE_CLAUDE_USE_API_KEY=0\n" in result.stdout
    # No key, no Claude Code sign-in: codex.
    (home / ".claude/.credentials.json").unlink()
    out = dry_run().stdout
    assert "rewriter: codex (no ANTHROPIC_API_KEY and no Claude Code sign-in" in out
    assert "| SWE_RETUNE_AGENT=codex\n" in out
    # Nothing at all: one missing input that names all three.
    (home / ".codex/auth.json").unlink()
    result = dry_run()
    assert result.returncode == 2
    assert "MISSING: a rewriter: ANTHROPIC_API_KEY" in result.stderr


def test_a_configured_endpoint_keeps_the_refusal_route(dry_run, tmp_path):
    synth = tmp_path / "synth.env"
    synth.write_text("OPENAI_API_KEY=x\n")
    out = dry_run(
        ANTHROPIC_API_KEY="k",
        SYNTH_ENV_FILE=str(synth),
        SYNTH_API_BASE="https://e",
        SYNTH_MODEL="m",
    ).stdout
    assert "| EVOLVE_CLAUDE_REFUSAL_ROUTE=1\n" in out
    assert f"| SYNTH_ENV_FILE={synth}\n" in out


def test_backend_follows_the_gpu_and_the_flag(dry_run):
    out = dry_run("--rewriter", "codex", GPU_NAME="NVIDIA H100 80GB HBM3").stdout
    assert "SWE_GEN_BACKEND" not in out
    out = dry_run("--rewriter", "codex", "--gen-backend", "torchtitan_wrapper").stdout
    assert "| SWE_GEN_BACKEND=torchtitan_wrapper\n" in out


def fake_cuda(root, nvcc_release, cudart):
    (root / "bin").mkdir(parents=True)
    (root / "include").mkdir()
    nvcc = root / "bin/nvcc"
    nvcc.write_text(
        f"#!/usr/bin/env bash\necho 'Cuda compilation tools, release {nvcc_release}, V{nvcc_release}.88'\n"
    )
    nvcc.chmod(0o755)
    (root / "include/cuda_runtime_api.h").write_text(
        f"#define CUDART_VERSION  {cudart}\n"
    )
    return root


def test_cuda_home_must_pair_nvcc_with_its_headers(dry_run, tmp_path):
    good = fake_cuda(tmp_path / "good", "13.0", 13000)
    result = dry_run("--rewriter", "codex", "--cuda-home", str(good))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"| CUDA_HOME={good}\n" in result.stdout
    bad = fake_cuda(tmp_path / "bad", "13.4", 13000)
    result = dry_run("--rewriter", "codex", "--cuda-home", str(bad))
    assert result.returncode == 2
    assert "MISSING: --cuda-home" in result.stderr
    # From the environment too, and left out of the run config when unset.
    assert (
        f"| CUDA_HOME={good}\n"
        in dry_run("--rewriter", "codex", CUDA_HOME=str(good)).stdout
    )
    assert "CUDA_HOME=" not in dry_run("--rewriter", "codex").stdout.split("== 6.")[1]


def qwen35_9b(model):
    """The Qwen3.5-9B shapes the KV sizing reads, and 18 GiB of (sparse) weights."""
    layers = (["linear_attention"] * 3 + ["full_attention"]) * 8
    (model / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 32,
                    "layer_types": layers,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                }
            }
        )
    )
    with open(model / "model.safetensors", "wb") as f:
        f.truncate(19_306_000_000)


JQ = shutil.which("jq")


@pytest.mark.skipif(JQ is None, reason="needs jq")
def test_b300_sizes_concurrency_from_its_kv_cache(dry_run, tmp_path):
    qwen35_9b(tmp_path / "model")
    out = dry_run("--rewriter", "codex", "--trainer-gpus", "3", JQ_BIN=JQ).stdout
    # vLLM reported 6,464,947 KV tokens per B300 at 0.85: 126 rollouts of 50K each.
    assert "SWE_ROLLOUT_CONCURRENCY=504\n" in out
    assert "SWE_EVAL_ROLLOUT_CONCURRENCY=126\n" in out
    assert "SWE_NUM_EVAL_ROLLOUT_WORKERS=16\n" in out
    assert "SWE_MAX_NUM_SEQS=126\n" in out
    out = dry_run(
        "--rewriter",
        "codex",
        "--trainer-gpus",
        "3",
        "--avg-context",
        "102400",
        JQ_BIN=JQ,
    ).stdout
    assert "SWE_ROLLOUT_CONCURRENCY=252\n" in out
    out = dry_run(
        "--rewriter",
        "codex",
        "--trainer-gpus",
        "3",
        "--rollout-concurrency",
        "200",
        JQ_BIN=JQ,
    ).stdout
    assert "SWE_ROLLOUT_CONCURRENCY=200\n" in out


@pytest.mark.skipif(JQ is None, reason="needs jq")
def test_h100_keeps_the_paper_runs_per_gpu_load(dry_run, tmp_path):
    # An H100's KV cache holds about 27 rollouts of 50K, under the paper's 30 per
    # GPU, so the paper's numbers stand: 1904 over 64 generators is 29.75 each.
    qwen35_9b(tmp_path / "model")
    out = dry_run(
        "--rewriter",
        "codex",
        "--trainer-gpus",
        "3",
        GPU_NAME="NVIDIA H100 80GB HBM3",
        GPU_MEM_MIB="81559",
        JQ_BIN=JQ,
    ).stdout
    assert "SWE_ROLLOUT_CONCURRENCY=119\n" in out  # (1904 * 4 + 32) // 64
    assert "SWE_EVAL_ROLLOUT_CONCURRENCY=14\n" in out
    assert "SWE_NUM_EVAL_ROLLOUT_WORKERS=14\n" in out
    assert "SWE_MAX_NUM_SEQS" not in out
    # The KV sizing is for B300 only: other GPUs keep the paper's load whatever
    # their memory.
    out = dry_run(
        "--rewriter",
        "codex",
        "--trainer-gpus",
        "3",
        GPU_NAME="NVIDIA H200",
        GPU_MEM_MIB="275040",
        JQ_BIN=JQ,
    ).stdout
    assert "SWE_ROLLOUT_CONCURRENCY=119\n" in out
    assert "SWE_MAX_NUM_SEQS" not in out

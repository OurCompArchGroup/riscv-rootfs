#!/usr/bin/env python3
"""Exercise workload exit propagation in a host-only fixture filesystem."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

WORKLOADS = Path(__file__).resolve().parents[1] / "xsai-workloads.sh"
LLAMA_WRAPPER = Path(__file__).resolve().parents[2] / "apps/llama.cpp/llama-xsai.sh"
ROOTFS_MAKEFILE = Path(__file__).resolve().parents[2] / "Makefile"
BENCHMARKS_DOC = Path(__file__).resolve().parents[2] / "apps/llama.cpp/BENCHMARKS.md"


class AiWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.scratch = Path(self.directory.name)
        self.bin_dir = self.scratch / "bin"
        self.models = self.scratch / "models"
        self.bin_dir.mkdir()
        self.models.mkdir()
        # Only fixture paths change. The control flow and shell status handling
        # come from the production workload script, under the init's set -eu.
        self.source = WORKLOADS.read_text().replace("/bin/", f"{self.bin_dir}/")
        self.source = self.source.replace("/root/", f"{self.models}/")

    def binary(self, name, body):
        path = self.bin_dir / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def run_workload(self, workload, **overrides):
        script = (
            "set -eu\n"
            'log(){ echo "$*"; }\n'
            'warn(){ echo "$*"; }\n'
            'run_workload_cmd(){ "$@"; }\n'
            + self.source
            + '\nWORKLOAD="' + workload + '"\n'
            + 'run_selected_workload\nexit "$WORKLOAD_STATUS"\n'
        )
        return subprocess.run(
            ["/bin/sh"], input=script, text=True, capture_output=True,
            env={**os.environ, **overrides},
        )

    def prepare_mnn(self, body):
        (self.models / "mobilenet-v2-int8.mnn").write_text("model")
        (self.models / "mnn-input-0.txt").write_text("input")
        self.binary("MNNV2Basic.out", body)

    def test_llama_backend_configuration_is_not_environment_driven(self):
        for path in (WORKLOADS, LLAMA_WRAPPER):
            source = path.read_text()
            for forbidden in (
                "configure_llama_env",
                "GGML_AME_",
                "XSAI_GGML_",
                "GGML_XSAI_OP_PROFILE",
                "GGML_XSAI_OP_PROGRESS",
                "--xsai",
                "--q8",
            ):
                self.assertNotIn(forbidden, source, f"{forbidden} in {path}")

    def test_xsai_bench_knobs_have_generation_consumer_and_docs(self):
        makefile = ROOTFS_MAKEFILE.read_text()
        declared = set(re.findall(r"^(XSAI_BENCH_[A-Z0-9_]+)\s*\?=", makefile, re.M))
        generated = set(re.findall(r'printf "(XSAI_BENCH_[A-Z0-9_]+)=', makefile))
        consumed = set(
            re.findall(r"\$\{(XSAI_BENCH_[A-Z0-9_]+)", WORKLOADS.read_text())
        )
        documented = set(re.findall(r"(XSAI_BENCH_[A-Z0-9_]+)", BENCHMARKS_DOC.read_text()))

        self.assertEqual(
            declared,
            {
                "XSAI_BENCH_MODELS",
                "XSAI_BENCH_PROMPT",
                "XSAI_BENCH_DECODE",
                "XSAI_BENCH_REPEATS",
                "XSAI_BENCH_WARMUP",
                "XSAI_BENCH_LAYERS",
                "XSAI_BENCH_FA",
                "XSAI_BENCH_TYPE_K",
                "XSAI_BENCH_TYPE_V",
                "XSAI_BENCH_THREADS",
            },
        )
        self.assertEqual(generated, declared)
        self.assertEqual(consumed, declared)
        self.assertEqual(documented, declared)

    def test_fake_bench_knobs_shape_the_llama_bench_command(self):
        self.binary("test-backend-ops", "exit 0")
        capture = self.scratch / "llama-bench-args"
        self.binary(
            "llama-bench",
            'printf "%s\\n" "$*" >> "$BENCH_CAPTURE"',
        )
        custom_model = self.models / "custom.gguf.om"
        result = self.run_workload(
            "llama-fake-bench-suite",
            BENCH_CAPTURE=str(capture),
            XSAI_BENCH_MODELS=str(custom_model),
            XSAI_BENCH_THREADS="3",
            XSAI_BENCH_PROMPT="257",
            XSAI_BENCH_DECODE="33",
            XSAI_BENCH_REPEATS="9",
            XSAI_BENCH_WARMUP="0",
            XSAI_BENCH_LAYERS="2",
            XSAI_BENCH_FA="1",
            XSAI_BENCH_TYPE_K="q8_0",
            XSAI_BENCH_TYPE_V="q8_0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        command = capture.read_text().strip()
        self.assertIn(f"--fake-like {custom_model}", command)
        for fragment in (
            "-t 3",
            "-p 257",
            "-n 33",
            "-r 9",
            "-fa 1",
            "-ctk q8_0",
            "-ctv q8_0",
            "--no-warmup",
            "--estimate-layers 2",
        ):
            self.assertIn(fragment, command)

        capture.unlink()
        result = self.run_workload(
            "llama-fake-bench-suite",
            BENCH_CAPTURE=str(capture),
            XSAI_BENCH_MODELS=str(custom_model),
            XSAI_BENCH_WARMUP="1",
            XSAI_BENCH_LAYERS="0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        command = capture.read_text().strip()
        self.assertNotIn("--no-warmup", command)
        self.assertNotIn("--estimate-layers", command)

    def test_mnn_failure_is_not_success(self):
        self.prepare_mnn("exit 7")
        result = self.run_workload("mnn-smoke")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIn("MNN_SMOKE_FAIL rc=7", result.stdout)
        self.assertNotIn("MNN_SMOKE_PASS", result.stdout)

    def test_mnn_empty_and_wrong_output_are_failures(self):
        self.prepare_mnn("exit 0")
        self.assertEqual(self.run_workload("mnn-smoke").returncode, 1)
        self.prepare_mnn("printf '0.1 0.9\\n' > output.txt")
        result = self.run_workload("mnn-smoke", XSAI_MNN_EXPECTED_ARGMAX="0")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("MNN_SMOKE_PASS", result.stdout)
        result = self.run_workload("mnn-smoke", XSAI_MNN_EXPECTED_ARGMAX="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MNN_SMOKE_PASS", result.stdout)

    def test_ncnn_reference_failure_and_diff_are_failures(self):
        self.binary("ncnn_ame_smoke", 'if [ "$1" = ref ]; then exit 9; fi')
        result = self.run_workload("ncnn-smoke")
        self.assertEqual(result.returncode, 9)
        self.assertNotIn("NCNN_AME_SMOKE_PASS", result.stdout)
        self.binary("ncnn_ame_smoke", 'printf "%s\\n" "$1" > "$2"')
        self.assertEqual(self.run_workload("ncnn-smoke").returncode, 1)

    def test_ncnn_optional_suite_propagates_failure(self):
        self.binary("ncnn_ame_smoke", 'printf "same\\n" > "$2"')
        self.binary("ncnn_test_convolution_3", "exit 6")
        result = self.run_workload("ncnn-smoke", XSAI_NCNN_TEST="1")
        self.assertEqual(result.returncode, 6)
        self.assertNotIn("NCNN_AME_SMOKE_PASS", result.stdout)
        result = self.run_workload("ncnn-smoke", XSAI_NCNN_TEST="0")
        self.assertEqual(result.returncode, 0)
        self.assertIn("NCNN_AME_SMOKE_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()

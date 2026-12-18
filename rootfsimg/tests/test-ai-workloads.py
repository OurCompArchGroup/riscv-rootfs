#!/usr/bin/env python3
"""Exercise workload exit propagation in a host-only fixture filesystem."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

WORKLOADS = Path(__file__).resolve().parents[1] / "xsai-workloads.sh"
ROOTFS_MAKEFILE = WORKLOADS.parents[1] / "Makefile"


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
            env={
                **os.environ,
                "LLAMA_MODEL": str(self.models / "llama-model.gguf"),
                **overrides,
            },
        )

    def prepare_mnn(self, body):
        (self.models / "mobilenet-v2-int8.mnn").write_text("model")
        (self.models / "mnn-input-0.txt").write_text("input")
        self.binary("MNNV2Basic.out", body)

    def prepare_llama(self, output="", rc=0):
        (self.models / "llama-model.gguf").write_text("model")
        self.binary(
            "llama-bench",
            f"""set -u
case " $* " in
  *" --fake-like "*|*" --estimate-layers "*) exit 91 ;;
esac
case " $* " in
  *" -p 256 "*) ;;
  *) exit 92 ;;
esac
case " $* " in
  *" -n 0 "*) ;;
  *) exit 93 ;;
esac
case " $* " in
  *" -t 1 "*) ;;
  *) exit 94 ;;
esac
case " $* " in
  *" -r 1 "*) ;;
  *) exit 95 ;;
esac
case " $* " in
  *" --no-warmup "*) ;;
  *) exit 93 ;;
esac
case "${{GGML_XSAI:-OFF}}" in
  ON|on|1|true|TRUE|yes|YES)
    case " $* " in *" -dev XSAI "*) ;; *) exit 96 ;; esac ;;
  *)
    case " $* " in *" -dev "*) exit 97 ;; esac ;;
esac
printf 'args: %s\\n' "$*"
printf '%s' '{output}'
exit {rc}""",
        )

    def prepare_backend_ops(self, output="", rc=0):
        self.binary(
            "test-backend-ops",
            f"""set -u
case " $* " in
  *" -o MUL_MAT "*|*" -p "*) ;;
  *) exit 91 ;;
esac
printf 'args: %s\\n' "$*"
printf '%s' '{output}'
exit {rc}""",
        )

    def assert_llama_bench_success(self, backend, **env):
        self.prepare_llama(
            f"| Qwen3 | 1G | 1B | {backend} | pp256 | 1 | n/a | 1.0 ± 0.1 |\\n"
        )
        result = self.run_workload("llama-bench", **env)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("LLAMA_BENCH_PASS backend=" + backend, result.stdout)
        self.assertNotIn("--fake-like", result.stdout)
        self.assertNotIn("--estimate-layers", result.stdout)
        return result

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

    def test_llama_bench_real_cpu_and_xsai_paths(self):
        cpu = self.assert_llama_bench_success("CPU", GGML_XSAI="OFF")
        self.assertNotIn("-dev XSAI", cpu.stdout)
        xsai = self.assert_llama_bench_success("XSAI", GGML_XSAI="ON")
        self.assertIn("-dev XSAI", xsai.stdout)

    def test_llama_bench_rejects_wrong_backend_or_estimated_row(self):
        self.prepare_llama(
            "| Qwen3 | 1G | 1B | CPU | pp256 | 1 | n/a | 1.0 ± 0.1 |\n"
        )
        result = self.run_workload("llama-bench", GGML_XSAI="ON")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("LLAMA_BENCH_PASS", result.stdout)

        self.prepare_llama(
            "| Qwen3 | 1G | 1B | XSAI | pp256 e[0,4)/28 | 1 | n/a | 1.0 ± 0.1 |\n"
        )
        result = self.run_workload("llama-bench", GGML_XSAI="ON")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("LLAMA_BENCH_PASS", result.stdout)

    def test_llama_bench_propagates_failure_and_missing_model(self):
        self.prepare_llama(rc=7)
        result = self.run_workload("llama-bench", GGML_XSAI="ON")
        self.assertEqual(result.returncode, 7)
        self.assertNotIn("LLAMA_BENCH_PASS", result.stdout)

        (self.models / "llama-model.gguf").unlink()
        result = self.run_workload("llama-bench", GGML_XSAI="OFF")
        self.assertEqual(result.returncode, 1)
        self.assertIn("LLAMA_BENCH_FAIL missing model", result.stdout)

    def test_backend_ops_explicit_selection_and_summary(self):
        ok = (
            "  Backend \x1b[1;32mXSAI\x1b[0m: \x1b[1;32mOK\x1b[0m\n"
            "  12/12 tests passed\n"
        )
        self.prepare_backend_ops(ok)
        result = self.run_workload("test-backend-ops", GGML_XSAI="ON")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("TEST_BACKEND_OPS_PASS backend=XSAI", result.stdout)
        self.assertIn("-b XSAI -o MUL_MAT", result.stdout)
        self.assertIn("type_a=(mxfp4|bf16|q8_0)", result.stdout)
        self.assertIn("m=(64|128|256|288)", result.stdout)

        cpu = "  Backend CPU: OK\n  1/1 tests passed\n"
        self.prepare_backend_ops(cpu)
        result = self.run_workload("test-backend-ops", GGML_XSAI="OFF")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("-b CPU -o MUL_MAT", result.stdout)

    def test_backend_ops_rejects_false_ok_and_zero_tests(self):
        cases = [
            "  Backend \x1b[1;32mXSAI\x1b[0m: \x1b[1;32mOK\x1b[0m\n  0/0 tests passed\n",
            "  Backend \x1b[1;32mXSAI\x1b[0m: \x1b[1;32mOK\x1b[0m\n",
            "  Backend CPU: OK\n  1/1 tests passed\n",
            "  Backend XSAI: OK\n  1/2 tests passed\n",
            "  Backend XSAI: FAIL\n  1/1 tests passed\n",
        ]
        for output in cases:
            with self.subTest(output=output):
                self.prepare_backend_ops(output)
                result = self.run_workload("test-backend-ops", GGML_XSAI="ON")
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("TEST_BACKEND_OPS_PASS", result.stdout)

    def test_rootfs_defaults_remove_legacy_ame_allocator_controls(self):
        source = WORKLOADS.read_text()
        makefile = ROOTFS_MAKEFILE.read_text()
        self.assertIn("XSAI_WORKLOAD ?= llama-bench", makefile)
        self.assertIn("GGML_XSAI ?= OFF", makefile)
        for token in (
            "XSAI_ALLOC_MODE",
            "GGML_AME_",
            "RISCV_AME",
            "XSAI_GGML_AME_LOG",
            "--fake-like",
            "--estimate-layers",
        ):
            self.assertNotIn(token, source)
            self.assertNotIn(token, makefile)


if __name__ == "__main__":
    unittest.main()

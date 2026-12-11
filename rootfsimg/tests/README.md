# Rootfs host-side tests

Run the tests from the rootfs repository:

```bash
make test
```

The target performs:

- shell syntax checks for the XSAI init, workload, and wrapper scripts;
- fixture-based workload exit propagation tests;
- `XSAI_BENCH_*` generation/consumer/documentation contract checks;
- fake-like benchmark argument-shaping tests;
- default and additive initramfs manifest boundary checks.

These tests do not require a RISC-V toolchain, QEMU, NEMU, PLDM, or FPGA.

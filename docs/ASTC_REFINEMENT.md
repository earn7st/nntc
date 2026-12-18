# ASTC refinement (Stages A, B and C)

Use a CUDA and ASTC enabled build. The default legacy path retains an RGBA8 L1 for C4/4 with bits1=8. To compress both textures use explicit CUDA, C4/4, bits1=8 and bc0=1. Use a separate output directory for each experiment.

    build/Release/nntc_encode.exe examples/pavingstones141_1k_source_material.json --backend cuda --c0 4 --c1 4 --l0 astc --astc-block 6 --astc-refine a --bc-refine 2 --bc-outer 0 --astc-report out/a/report.json -o out/a/

- `--astc-refine legacy|baseline|a|b|c` stops after the original solve, L1 packing, or decoder refit. B continues from A with L1 frozen, reassembles the L0 quadratic, refines the existing L0 blocks and refits the decoder. C alternates L1, L0 and decoder optimization after B.
- `--astc-block1 4|6|8` overrides the L1 block side in baseline and a. Default follows L0.
- `--astc-report FILE` records cumulative stages and enables dual KTX payload and float parameter readback checks. LDR reconstruction follows the existing UNORM8 convention. Mip chains stay in native encoder orientation.
- Legacy measurements come after the original final refit. Baseline retains that decoder. A solves one shared decoder on both decoded ASTC chains with fixed ranges. Neither modifies the initial L0 payload.

Run `python tests/astc_check.py build/Release/nntc_encode.exe --cuda` for regression checks and `python tests/astc_refine_benchmark.py` for both materials at 4, 6 and 8. Use `--collect` to rebuild tables from existing reports. Outputs are under `out/astc_refinement`. Use `--out` to isolate other configurations. Centre and sampled are base-level floating-point PSNR. Texture and mip CSVs report RGB 8-bit PSNR against each source mip. A minimizes weighted error, so individual metrics can decrease.

## Stage B

Run python tests/astc_refine_benchmark.py --mode b --out out/astc_refinement_b to keep Stage A results separate.
The encoder accepts --astc-b-iters N (default 1) and --astc-refine-rounds N (default 2) in mode b.
Each iteration keeps both ranges and L1 bytes fixed. A non-improving weighted objective restores L0 and the decoder and stops.
Intermediate accepted iterations are b_iter_N in JSON and the final state is b.

## Stage C and B3 control

Run python tests/astc_refine_benchmark.py --mode c --out out/astc_refinement_c for six groups.
Use --collect with the same arguments to regenerate tables. The final KTX and descriptor belong to C.
The JSON includes intermediate iterations. Summary tables compare Legacy, Baseline, A, B1, B3, C.

Use --astc-refine c for normal encoding. --astc-c-iters defaults to two iterations after B.
Each iteration rebuilds the unregularized L1 stencil on the current decoded planes, searches existing
physical L1 blocks, verifies the predicted change against the measured weighted objective, then rebuilds
the L0 stencil, refines L0 and solves the shared decoder. Non-improvement restores both textures and decoder.
--astc-refine-rounds applies to both searches. --astc-block1 can differ from --astc-block.

With --astc-report FILE and --astc-compare-b3 the encoder measures an extra B3 branch after B1.
It restores B1 before C. encode_seconds starts at source loading and includes physical checks and
solver acceptance tests. It excludes the intermediate report measurements, control branch in C,
branch restore and final export. B3 and C have equal outer iteration counts and different work per iteration.

# llama-tt Metalium CPU audit (2026-11-30 night)

Card never opened. Host: tens. tt-metal: `/home/jake/tt-metal` (0.83-dev, `build_Release`).

## Builds (rebuilt 23:17 PST)

| Dir | Role | CMake |
|-----|------|-------|
| `build-nock` | Switch: custom kernels declined -> CPU | `GGML_METALIUM_HACK_DISABLE_CUSTOM_KERNELS=ON` |
| `build-kernelport` | Rewrite: custom kernels on | HACK=OFF |

Runtime override: `GGML_METALIUM_CUSTOM_KERNELS=0|1` (`metalium_custom_kernels_enabled` in `ggml-metalium-internal.hpp`).

Scripts: `./build-nock.sh`, `./build-kernelport.sh` (no card, `-j2`).

## Custom kernel inventory (source-embedded; JIT on device)

RoPE normal/NeoX, soft_max, embedding fold/gather, wkv7 chunked/decodeL, slice_write_folded_dm.

## Audit findings

- Host API port to ttnn::Tensor / Blackhole / `build_Release` already in tree.
- No live `float_to_int16` / `int32_to_float` / `RoundMode::NearestEven` in kernels.
- `convert<vFloat>(vInt, RoundMode::Nearest)` still valid in current SFPI for `block_lane_id`.
- `ADDR_MOD_SET_Base_ADDR32` correctly gated for Wormhole-only.
- Hardened RoPE `vector_sin_phase` to use tt-metal magic int `1262485504`.

## Host golden

`runs/2026-12-01/rope_host_golden.py` (FP32 mirror of sinpi + range-reduce):

```
samples=8192 max_rope_abs_err=2.23e-6 poly_max_abs_err=1.19e-7
PASS
```

## Residual (9 AM card only)

1. On-device JIT of embedded kernels on Blackhole
2. End-to-end correct text vs CPU `-ngl 0`
3. Range-reduce assumes `|phase| < 2^22` (OK for short SmolLM2)

## 9 AM order

1. CPU `-ngl 0` reference
2. `build-nock/bin/llama-cli` + `GGML_METALIUM_PRINT_REJECTED_OPS=1`
3. `build-kernelport/bin/llama-cli` (custom kernels on)
4. GitHub only if both produce correct text

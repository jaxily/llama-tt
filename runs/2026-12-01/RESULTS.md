# Card test results

## Switch (`build-nock`, custom kernels OFF) — PASS
Coherent text; RoPE rejected to CPU. vs CPU greedy: 17/31 word prefix.

## Rewrite (`build-kernelport`, custom kernels ON)

### First run — FAIL
`ggml-metalium.cpp:691 GGML_ASSERT(src_idx < buf_size)` after RoPE JIT.

### Fix
`copy_tt_tensor_to_host_pointer`:
1. Read logical/padded shape from post-untilize HOST tensor (not pre-untilize TILE).
2. Left-pad strides into the same 4D layout as `nshape` (rank<4 was misaligned).
3. Build strides from logical vs padded volume to match `view.size()`.

### Retest (`rewrite2.*`) — PASS (no crash, coherent text)
- Exit 0; no GGML_ASSERT
- RoPE not rejected (on device); rejects: GET_ROWS, FLASH_ATTN_EXT, some MUL_MAT
- Text: "The capital of France is Paris, a city known for its historical landmarks, culture, and cuisine..."
- vs CPU greedy: 5/31 word prefix (coherent answer, not token-identical)


## Polish pass (post rewrite2)

### Changes on tens (`ggml-metalium.cpp` / internal.hpp)
- GQA `MUL_MAT`: accept head-axis broadcast when one `ne[2]` divides the other; `ttnn::repeat` before matmul
- `GET_ROWS`: raise index limit 256→2048 (clears SmolLM2 `-c 512` gathers)
- `SET_ROWS`: map `I64` indices→`UINT32` upload; allow single-element index writes for KV
- `GGML_METALIUM_CUSTOM_ROPE=0`: keep other custom kernels but force RoPE onto CPU
- Removed debug `fmt::println` in `set_rows`

### Card results (SmolLM2-135M-Instruct Q8, greedy, `-c 512`, prompt “The capital of France is”)

| Run | Config | vs CPU words | Decode tok/s | Notes |
|-----|--------|--------------|--------------|-------|
| switch | custom OFF | 17/31 | ~27 | RoPE/FA/GET_ROWS/MUL_MAT rejects |
| rewrite3 | GQA on, RoPE on, -nkvo | 5/31 | ~29 | no MUL_MAT rejects |
| rewrite5 | +GET_ROWS, RoPE on, -nkvo | 5/31 | **~57** | GET_ROWS rejects gone |
| rewrite6/8 | +GET_ROWS, **RoPE=CPU**, -nkvo | **17/31** | **~64** | matches switch quality; best rewrite |
| rewrite7/9 | SET_ROWS (no -nkvo) | poor / slower | — | SET_ROWS runs but quality/speed regress; keep `-nkvo` |

**Verdict:** On-device RoPE is the remaining quality gap (host golden ~2e-6 but greedy tokens diverge). Recommended rewrite flags until RoPE SFPI is fixed:

```
GGML_METALIUM_CUSTOM_KERNELS=1 GGML_METALIUM_CUSTOM_ROPE=0
./build-kernelport/bin/llama-completion ... -ngl 99 -nkvo -c 512 --temp 0
```

GitHub still gated: coherent Paris text yes; strict CPU token match only with RoPE on CPU (same as switch).


### Final recommended rewrite defaults (after polish)
- On-device RoPE **defaults OFF** (`GGML_METALIUM_CUSTOM_ROPE` unset); opt in with `=1`
- Use `-nkvo` (SET_ROWS still corrupts KV without it)
- rewrite10 (defaults): **17/31 vs CPU**, **exact match vs switch**, **~60 tok/s** decode


See also [STATUS.md](./STATUS.md) (full Dec 1 writeup) and [PERF.md](./PERF.md).

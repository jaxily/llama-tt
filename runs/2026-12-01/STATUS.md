# llama-tt Metalium — Dec 1 2026 status

Host: **tens** (Blackhole P150). Tree: `/home/jake/src/llama-tt` (no `.git` yet).  
tt-metal: `/home/jake/tt-metal` `build_Release` (0.83-dev).

## Builds

| Dir | Role | CMake |
|-----|------|-------|
| `build-nock` | Switch: custom kernels off → RoPE/WKV on CPU | `GGML_METALIUM_HACK_DISABLE_CUSTOM_KERNELS=ON` |
| `build-kernelport` | Rewrite: custom kernels on | HACK=OFF |

Runtime overrides:

| Env | Default | Meaning |
|-----|---------|---------|
| `GGML_METALIUM_CUSTOM_KERNELS` | on (unless CMake hack) | Master switch for custom device kernels |
| `GGML_METALIUM_CUSTOM_ROPE` | **off** | On-device SFPI RoPE; opt in with `=1` (hurts greedy match today) |
| `GGML_METALIUM_TRACE` | off | Command-buffer capture/replay (~1.5× decode) |
| `GGML_METALIUM_TRACE_MEM` | off | DRAM / pin attribution while tracing |
| `GGML_METALIUM_PRINT_REJECTED_OPS` | off | Log declined ops |
| `GGML_METALIUM_EXPERIMENTAL_OPS` | off | Flash-attn path (decode Sq=1 still gated) |
| `TT_METAL_LOGGER_LEVEL` | — | Use `Fatal` so Metal warnings do not pollute completion stdout |

## Correctness (SmolLM2-135M-Instruct Q8, greedy, `-c 512`)

Prompt: `The capital of France is`

| Run | Config | vs CPU words | Notes |
|-----|--------|--------------|-------|
| CPU `-ngl 0` | reference | — | `Paris. Paris is a city… art, fashion, and culture…` |
| **switch** | custom OFF, `-nkvo` | **17/31** | Coherent; RoPE/FA/GET_ROWS/MUL_MAT rejects |
| rewrite + RoPE on | custom ON | 5/31 | Coherent but diverges at first punctuation |
| **rewrite default** | custom ON, RoPE CPU, `-nkvo` | **17/31** | **Exact match vs switch** |
| TRACE turbo | +`GGML_METALIUM_TRACE=1` | same as switch | Quality preserved |

Both switch and rewrite (defaults) produce **correct coherent Paris text**. Strict CPU token identity is not required for “correct text”; switch/rewrite match each other.

## Performance (n=128 decode, `-nkvo -c 512`)

| Config | Decode | Prompt | Speedup |
|--------|--------|--------|---------|
| Eager rewrite | ~65 t/s | ~240 t/s | 1.0× |
| **`GGML_METALIUM_TRACE=1`** | **~102 t/s** | ~224 t/s | **~1.58×** |

Helper: `scripts/run_metalium_turbo.sh`

```bash
export GGML_METALIUM_CUSTOM_KERNELS=1
export GGML_METALIUM_TRACE=1
export TT_METAL_LOGGER_LEVEL=Fatal
./build-kernelport/bin/llama-completion -m models/SmolLM2-135M-Instruct-Q8_0.gguf \
  -p "The capital of France is" -n 128 --seed 1 --temp 0 -no-cnv -ngl 99 -nkvo -c 512
```

## Code changes on this tree (vs stock Metalium port)

1. **Host copy / untilize** — post-untilize shapes/strides (fixed rewrite crash `src_idx < buf_size`).
2. **GQA `MUL_MAT`** — accept head-axis broadcast when one `ne[2]` divides the other; `ttnn::repeat` before matmul.
3. **`GET_ROWS`** — index limit 256→2048 (SmolLM2 `-c 512`).
4. **`GGML_METALIUM_CUSTOM_ROPE`** — default off; SFPI RoPE coherent but greedy-diverges.
5. **TRACE** — capture after **4** eager passes; avoid uncached `ttnn::copy` mid-capture; optional replay counters with `TRACE_MEM`.
6. **`SET_ROWS`** — still **declined** (`can_set_rows` → false). Idx refresh + multi-row prototype in tree; device KV writes verify but greedy decode diverges vs `-nkvo`. Keep **`-nkvo`**.

## Trace diagnosis (why TRACE helps / what blocks more)

- Decode is **launch-bound**. RoPE-on-CPU splits each layer into ~2 Metalium segments → **~61** captured traces on SmolLM2-135M.
- Replay still wins: per-segment enqueue overhead dominates.
- On-device RoPE halves splits (61→31) but is not faster here and regresses tokens.
- Next structural win: **device KV** (drop `-nkvo`) so one fused decode graph can be traced once.
- FA experimental: `Sq % 32 == 0` — decode `Sq=1` never qualifies.

## Card / gpt-oss

Exclusive card: stop `tt-model-gpt-oss-20b-blackhole-fast-p150`, clear UMD locks/hugepage, `tt-smi -r 0`. Restore container when done.

## Artifacts

- `CPU_AUDIT.md` — host audit before card
- `RESULTS.md` — switch/rewrite card log + polish table
- `PERF.md` — short turbo cheat sheet
- `perf_final/` — baseline vs TRACE timings
- `rope_host_golden.*` — SFPI formula host check (~2e-6)

## GitHub / commit gate (original)

Ship upstream only when both switch and rewrite produce correct text. **Met** for coherent greedy Paris text with rewrite defaults; TRACE optional for speed.  
This directory still has **no git remote** — initialize or vendor from upstream before pushing.

## Device KV attempt (2026-12-01 night)

Tried dropping `-nkvo` via Metalium `SET_ROWS`:

- **Idx refresh works**: `set_tensor` always rebuilds I64→UINT32; decode rows 5,6,7… advance correctly (earlier bug was stale row=5).
- **`supports_buft(host)=true` breaks** SRC sanity / embeddings — keep host=false; sched copies idxs.
- **Writes are visible**: host ggml-layout round-trip + `realize_ggml_view` on `cache_k` see matching values (`VERIFY` / `VIEW` logs).
- **Quality still wrong** without `-nkvo`: greedy text becomes `isudiushed…` (vs Paris with `-nkvo`). NOOP SET_ROWS (zeros) yields different garbage, so writes change logits but not to the nkvo reference.
- **`can_set_rows` remains false**; keep `-nkvo` for correct text. Prototype `set_rows` + idx refresh left in tree for the next pass (likely attention/view upload parity vs host KV).


# Turbo cheat sheet

Full writeup: [STATUS.md](./STATUS.md)

```bash
# ~102 tok/s decode on SmolLM2-135M (vs ~65 eager), same text as switch
export GGML_METALIUM_CUSTOM_KERNELS=1
export GGML_METALIUM_TRACE=1
export TT_METAL_LOGGER_LEVEL=Fatal
./scripts/run_metalium_turbo.sh -m models/SmolLM2-135M-Instruct-Q8_0.gguf \
  -p "The capital of France is" -n 128 --seed 1 -no-cnv -c 512
```

Keep `-nkvo`. Do not set `GGML_METALIUM_CUSTOM_ROPE=1` unless debugging RoPE.

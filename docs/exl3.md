# DeepSeek V4.1 Flash 1214 EXL3 on NVIDIA

This branch loads the [joaosump 2.25 bpw checkpoint](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw).
The NVIDIA server and CPU expert pool read the original 2 and 2.5 bpw mul1 streams.
The loader expects adjacent F16 `suh` and `svh`, an I32 `mul1` marker and an I16 trellis for each expert matrix.
The NVIDIA engine reads the six-bit attention, shared experts and output head directly from the same shards.
Decode multiplies from the packed stream. Prefill decodes one inner matrix at a time into the existing cuBLAS scratch buffer.
The main GPU and the DSpark GPU both keep the head in EXL3. No dense sidecar is needed.

## Prepare the checkpoint

Use a directory containing the 27 EXL3 shards, their index, config and tokenizer.
Place `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` from the
[official 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
in that directory. They provide the FP8 Engram tables. Use Python with NumPy, SymPy and tokenizers, Rust and CUDA 13.
Run the preparation commands again whenever the checkpoint changes.

```sh
model=/path/to/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw
python3 quant/v41/exl3_engram.py "$model"
CUDA_ARCHS=86 cargo build --locked --release -p dsx --features cuda --bin dsx-server
target/release/dsx-server --model "$model" --tokenizer "$model/tokenizer.json" \
    --no-vision --ctx 262144 --arena-gb 106 --host 127.0.0.1 --port 8090
```

The example targets two RTX 3090s. Adjust the architecture, context and pinned RAM arena for the host.
For [DSpark](dspark.md), put the official **1214** config, index and shards 44–46 in a separate
`$model/dspark` directory and add `--dspark "$model/dspark"` to the server command.
Keep the EXL3 index at the root. The official index covers the draft weights.
Set `DSX_DSPARK_ALWAYS=1` to require DSpark and propose the full five-token block on every eligible
text step, including new text. Context and output budgets still apply. The main model verifies each
proposal and resamples on rejection. This mode leaves persisted adaptive statistics untouched.
By default DSX drafts adaptively on repeated text. `DSX_DSPARK_REQUIRED=1` alone requires the drafter
at startup and retains adaptive scheduling. The final streamed chat timings report the request's
verified and accepted proposal counts as `draft_n` and `draft_n_accepted`.
An optional `--rank` file uses the usual DSX list of layer, expert and count triples.

## Validation

```sh
cargo test --locked --release -p dsx-core --test exl3
cargo test --locked --release -p dsx --lib cpu::exl3
CUDA_ARCHS=86 cargo test --locked --release -p dsx --features cuda --lib six_bit_dense -- --ignored --nocapture
CUDA_ARCHS=86 cargo test --locked --release -p dsx --features cuda --test gpu_exl3 -- --ignored --nocapture
```

The tests check tensor-core positions against ExLlamaV3 fixtures, compare AVX2 group accumulation with scalar arithmetic,
and exercise raw and resident CUDA prefill and CPU/GPU expert decode at both bit widths.
Routed expert decode uses DSX's per-256 int8 activations and the affine mul1 codebook.
The six-bit dense test compares strided grouped projections, single-token decode, multi-token verification
and both prefill input types against an FP16 reference. Dense decode uses FP32 activations and accumulation.

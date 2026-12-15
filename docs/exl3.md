# DeepSeek V4.1 Flash 1214 EXL3 on NVIDIA

This branch loads the [joaosump 2.25 bpw checkpoint](https://huggingface.co/joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw).
The NVIDIA server and CPU expert pool read the original 2 and 2.5 bpw mul1 streams.
The loader expects adjacent F16 `suh` and `svh`, an I32 `mul1` marker and an I16 trellis for each expert matrix.
The dense preparation step expands the six-bit matrices to FP16 for DSX's dense kernels.
It preserves all source shards and needs about 13 GB of additional disk space.

## Prepare the checkpoint

Use a directory containing the 27 EXL3 shards, their index, config and tokenizer.
Place `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` from the
[official 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
in that directory. They provide the FP8 Engram tables. Use Python with NumPy, SymPy and tokenizers, Rust and CUDA 13.
Run the preparation commands again whenever the checkpoint changes.

```sh
model=/path/to/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw
python3 quant/v41/exl3_engram.py "$model"
cargo run --locked --release -p dsx-core --bin dsx-exl3 -- "$model"
CUDA_ARCHS=86 cargo build --locked --release -p dsx --features cuda --bin dsx-server
target/release/dsx-server --model "$model" --tokenizer "$model/tokenizer.json" \
    --no-vision --ctx 262144 --arena-gb 106 --host 127.0.0.1 --port 8090
```

The example targets two RTX 3090s. Adjust the architecture, context and pinned RAM arena for the host.
For [DSpark](dspark.md), put the official **1214** config, index and shards 44–46 in a separate
`$model/dspark` directory and add `--dspark "$model/dspark"` to the server command.
Keep the EXL3 index at the root. The official index covers the draft weights.
DSX chooses when to draft based on repeated text and measured speed. With a drafter loaded,
the final streamed chat timings include `draft_n` and `draft_n_accepted` for that request.
Both can be zero on new text. Set `DSX_DSPARK_REQUIRED=1` to require a working drafter at startup
and override the controller's week-long unload period. Draft length remains adaptive.
An optional `--rank` file uses the usual DSX list of layer, expert and count triples.

## Validation

```sh
cargo test --locked --release -p dsx-core --test exl3
cargo test --locked --release -p dsx --lib cpu::exl3
CUDA_ARCHS=86 cargo test --locked --release -p dsx --features cuda --test gpu_exl3 -- --ignored --nocapture
```

The tests check tensor-core positions against ExLlamaV3 fixtures, compare AVX2 group accumulation with scalar arithmetic,
and exercise raw and resident CUDA prefill and CPU/GPU expert decode at both bit widths.
Decode uses DSX's per-256 int8 activations and the affine mul1 codebook. Prefill rounds codebook values to FP16.

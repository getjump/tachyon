# tachyon-formats fuzz targets

Run a target from this directory with nightly Rust and `cargo-fuzz`:

```sh
cargo +nightly fuzz run gguf_parse
cargo +nightly fuzz run safetensors_parse
cargo +nightly fuzz run dequant
```

`dequant` parses a GGUF image and dequantizes every Q4_K/Q6_K tensor up to
1 MiB; safetensors carries no K-quant payloads, so there is nothing to
dequantize there.

## Seed corpus

`corpus/<target>/` holds the checked-in seeds. Regenerate them from the
byte-level builders in `gen_corpus.py` (standard library only):

```sh
python3 gen_corpus.py
```

Each seed is under 1 KiB and parses; the `truncated_*` seeds are rejected.
Keep new seeds small: never add multi-MB model files here.

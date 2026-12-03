# mega_kernel_ascend

Ascend blade ModelBuilder (`make_*` → named compute / OpGraph).

- Ops tests: [`test/ops/README.md`](test/ops/README.md)
- Decentralized Scoreboard Architecture (`mega_triton_kernel` on Ascend):
  [`decentralized scoreboard design`](docs/decentralized_scoreboard_architecture.md)
- KV-quant Sparse FlashAttention:
  [`design guide`](docs/kv_quant_sparse_flash_attention_design.md) /
  [`fusion guide`](docs/kv_quant_sparse_flash_attention_fuse.md)
- **Dev helpers** (TD header/bin sync into a sibling Ascend tree, not runtime):
  [`dev_tools/README.md`](dev_tools/README.md) /
  [`dev_tools/README.zh.md`](dev_tools/README.zh.md)

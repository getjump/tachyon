# Agent session replay (tachyon vs other engines on one Mac)

1. Record a real session once: `python3 proxy.py --upstream http://127.0.0.1:9000 --out sessions/<name>`,
   point the harness (omp `harness/omp/models.yml` baseUrl) at `http://127.0.0.1:9100/v1` and work.
2. Replay the same requests against each engine, one at a time (one 32 GB model in memory):
   `python3 replay.py --dir sessions/<name> --url <server> --model <id> --label <engine> > <engine>.jsonl`
3. Compare the summary lines: `ttft_first_s` (cold), `ttft_rest_median_s` / `ttft_rest_max_s` (turn N),
   `decode_median_tok_s`, `wall_s`, `loops`.

Identical contexts for every engine (recorded assistant turns), greedy, `--max-tokens` output budget.
The proxy also keeps `x-tachyon-session` and `x-tachyon-prefix` and the replay sends them back: they
decide which requests may evict prefix snapshots (an agent's side requests only read them), so a
replay without them measures a different cache policy than the live session. Recordings made before
the headers were kept replay without them.
Sessions contain prompts and file contents from the harness: keep them local (`sessions/` is gitignored).

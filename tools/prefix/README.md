# tools/prefix

Measures how much of a recorded session a prefix cache can reuse.

Record a session:

```sh
b70-serve <snapshot-or-repo> --log-requests /path/to/log
```

Each request is written to `/path/to/log/NNNNNN.json`, counted from 1 at each server start: `t_start`, `t_first_token` and
`t_end` (seconds of a monotonic clock), `endpoint`, `request` (the body as received), `prompt_ids`, `out_ids` and
`response_text` (the generated text before tool calls are parsed). The files hold the full text of prompts and answers.

Analyse it:

```sh
python3 tools/prefix/analyze_log.py /path/to/log
```

For each request it prints the prompt length, the longest prefix shared with the previous request and with any earlier one,
where that match ends, and the prompt tokens a perfect prefix cache would reuse, then the total share.

Tests: `python3 tools/prefix/test_analyze_log.py`

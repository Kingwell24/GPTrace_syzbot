# GPTrace + syzbot smoke test commands

## 1) Prepare raw report layout

Store each bug under its own directory so GPTrace's built-in ground-truth analysis
can use the parent directory name as the bug label:

```text
raw_reports/
  1ab243d3eebb2aabf4a4/
    report_2025-09-04.txt
    report_2025-09-05.txt
  <extid_2>/
    report_a.txt
    report_b.txt
```

## 2) Convert raw syzbot reports to GPTrace inputs

```bash
python syzbot_to_gptrace.py raw_reports --out dataset_syzbot
```

This creates:

```text
dataset_syzbot/
  traces/
  asan/
  manifest.jsonl
```

## 3) Patch Stella max_seq_length recommendation

Apply the diff in `local_llm_api_stella_fix.diff` or manually change
`token_limit=131072` to `token_limit=512` for `dunzhang_stella_en_1_5b_v5`.

## 4) Run GPTrace with local Stella

If you installed GPTrace as a package, you can use the module form below.
If you are running directly from the original repository, replace it with that
repo's actual entrypoint (for example `python src/gptrace/gptrace.py ...`).

```bash
python -m gptrace.gptrace \
  dataset_syzbot/traces \
  -a dataset_syzbot/asan \
  --huggingface dunzhang_stella_en_1_5b_v5 \
  -o out_syzbot \
  -g -v
```

## 5) Suggested ablations

### trace only
```bash
python -m gptrace.gptrace dataset_syzbot/traces \
  --huggingface dunzhang_stella_en_1_5b_v5 -o out_trace_only -g -v
```

### asan only
```bash
python -m gptrace.gptrace dataset_syzbot/traces \
  -a dataset_syzbot/asan --asan_only \
  --huggingface dunzhang_stella_en_1_5b_v5 -o out_asan_only -g -v
```

### higher retained dimension
```bash
python -m gptrace.gptrace dataset_syzbot/traces \
  -a dataset_syzbot/asan \
  --huggingface dunzhang_stella_en_1_5b_v5 \
  -d 256 -o out_dim256 -g -v
```

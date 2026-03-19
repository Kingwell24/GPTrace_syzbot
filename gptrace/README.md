# GPTrace: Effective Crash Deduplication Using LLM Embeddings

This project is not maintained.
It has been published as part of the following conference paper:

> Patrick Herter, Vincent Ahlrichs, Ridvan Açilan, and Julian Horsch. 2026.
> GPTrace: Effective Crash Deduplication Using LLM Embeddings. In 2026
> IEEE/ACM 48th International Conference on Software Engineering (ICSE ’26),
> April 12–18, 2026, Rio de Janeiro, Brazil. ACM, New York, NY, USA, 12 pages.
> <https://doi.org/10.1145/3744916.3773161>

GPTrace is a tool for deduplicating fuzzing crashes.
It takes as input data sources such as stack traces or ASAn reports that are
associated to crashes of a binary and aims to group those inputs together that
have the same underlying root cause.
For more details, consult our paper.

## Requirements

Python 3 with pip and venv

## Preparation

- If you already have [uv](https://github.com/astral-sh/uv) installed, skip this
  step.
  Otherwise, install it either on your host by following the steps from the
  official [documentation](https://docs.astral.sh/uv/) or in a Python virtual
  environment:

  ```bash
  python -m venv gptrace/.venv
  source gptrace/.venv/bin/activate
  pip install uv
  ```

- Now GPTrace should be usable as follows:

  ```bash
  uv run gptrace --help
  ```

## Usage

- We provide a Python script that collects the stack traces and ASan reports
  that GPTrace analyzes.
  This can be invoked as follows:

  ```bash
  uv collect_data -c /path/to/inputs -o /outpath/of/traces --verify_crash -- /path/to/binary --some-args @@ --more-args
  ```

  Here `@@` will be replaced with the path of the inputs from `/path/to/inputs`.
  If no `@@` is supplied, inputs will be supplied to stdin.

- GPTrace can then be run as follows:

  ```bash
  uv run gptrace --openai -o /outpath/of/results -a /path/to/asanlogs /path/to/stacktraces
  ```

  To obtain embeddings from OpenAI, store an OpenAI API Key to the `OPENAI_API_KEY`
  environment variable before running `gptrace`.

- Consult `uv run collect_data --help` and `uv run gptrace --help` for
  information on the available command line flags.
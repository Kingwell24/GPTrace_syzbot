# Stack trace creation script

Helper script to gather stack traces from provided crashing inputs.

If the binary was compiled with ASAN, run

```bash
export ASAN_OPTIONS=abort_on_error=1:symbolize=0:allocator_may_return_null=1`
```

before executing this script.

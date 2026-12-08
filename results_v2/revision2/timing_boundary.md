# Registered timing boundary

- The registered eager GPU input is allocated on CUDA before timing
  (`v2/efficiency.py:93`); CPU input is already a tensor. No resizing,
  normalization, host-to-device input transfer, or CPU output transfer is
  included in the eager timing.
- `latency()` performs 100 untimed forwards; each timed GPU forward synchronizes
  immediately before and after it (`v2/efficiency.py:38`).
  Throughput synchronizes around blocks of 50 forwards after untimed warmups
  (`v2/efficiency.py:53`).
- Follow-up creates the fixed device tensor before timing
  (`v2/followup.py:335`). CUDA ORT pre-binds device input/output buffers
  (`v2/followup.py:254`). Compile creation plus the first three forwards and
  synchronization are outside `latency()` (`v2/followup.py:350`); the
  subsequent 100 untimed warmup calls also exclude setup or graph capture
  occurring in those calls from the reported timing.

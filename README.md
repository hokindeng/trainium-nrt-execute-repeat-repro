# nrt_execute_repeat returns NRT_INVALID for repeat_count > 1

**Area:** runtime · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

With the same model and tensor sets that `nrt_execute` runs correctly, `nrt_execute_repeat(..., 1)` succeeds and `nrt_execute_repeat(..., 2)` or `10` returns `NRT_INVALID` (2). The runtime log says `Supports for loops on the host is deprecated`, but `nrt.h` still documents the call with no deprecation note.

## Expected

Either the call works as `nrt.h` documents, or the header marks it deprecated and the status says why (`NRT_INVALID` suggests a bad NEFF or tensor).

## Why it matters

Users follow the header, get `NRT_INVALID`, and look for a problem in their model.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` nrt_ctypes.py (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
nrt_execute vs nrt_execute_repeat on the same model and tensor sets
nrt_execute(model, in, out)            -> status 0 (NRT_SUCCESS), output[0,0] = 1.0 (expected 1.0)
nrt_execute_repeat(model, in, out,  1) -> status 0 (NRT_SUCCESS)
nrt_execute_repeat(model, in, out,  2) -> status 2 (NRT_INVALID)
nrt_execute_repeat(model, in, out, 10) -> status 2 (NRT_INVALID)
nrt_execute again afterwards           -> status 0 (NRT_SUCCESS)

VERDICT: REPRODUCED -- nrt_execute works; nrt_execute_repeat fails for repeat_count [2, 10]
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0

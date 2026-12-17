#!/usr/bin/env python3
"""nrt_execute_repeat returns NRT_INVALID (2) for a model that nrt_execute runs fine with the
very same model handle and tensor sets.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nrt_ctypes as C
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 16


@nki.jit
def add_one(x):
    out = nl.ndarray(x.shape, nl.float32, buffer=nl.shared_hbm)
    t = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1.0)
    nisa.dma_copy(dst=out, src=t)
    return out


def main():
    trn.header("nrt_execute vs nrt_execute_repeat on the same model and tensor sets")
    x = np.zeros((P, F), np.float32)
    neff, _ = trn.compile_trn2(add_one, x)
    io = trn.neff_io(neff)
    (in_name,), (out_name,) = list(io["inputs"]), list(io["outputs"])
    L = C.lib()
    C.init(L)
    model = C.load(L, neff)
    st_a, a = C.tensor(L, x.nbytes, "x")
    st_b, b = C.tensor(L, x.nbytes, "y")
    C.check(st_a or st_b, "nrt_tensor_allocate")
    C.check(L.nrt_tensor_write(a, x.ctypes.data, 0, x.nbytes), "write")
    ins, outs = C.tensor_set(L, [(in_name, a)]), C.tensor_set(L, [(out_name, b)])

    st = L.nrt_execute(model, ins, outs)
    y = np.empty_like(x)
    L.nrt_tensor_read(b, y.ctypes.data, 0, y.nbytes)
    print(f"nrt_execute(model, in, out)            -> status {C.name(st)}, output[0,0] = {y[0, 0]} (expected 1.0)")
    results = {}
    for n in (1, 2, 10):
        results[n] = L.nrt_execute_repeat(model, ins, outs, n)
        print(f"nrt_execute_repeat(model, in, out, {n:2d}) -> status {C.name(results[n])}")
    st2 = L.nrt_execute(model, ins, outs)
    print(f"nrt_execute again afterwards           -> status {C.name(st2)}")
    bad = [n for n, s in results.items() if s != 0]
    return trn.verdict(st == 0 and bool(bad), f"nrt_execute works; nrt_execute_repeat fails for repeat_count {bad}")


if __name__ == "__main__":
    sys.exit(main())

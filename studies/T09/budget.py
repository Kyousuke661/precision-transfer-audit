"""CPU development extrapolation only. No GPU performance claim."""
from time import perf_counter
from pathlib import Path
import platform
import torch as t
from test_t09 import fake,e,inp,job,CONDITIONS
import numpy as np

def estimate():
    old=t.get_num_threads()
    t.set_num_threads(1)
    try:
        w=fake()
        batch=32
        length=64
        n=6*2*sum(n for _,n,_ in inp.PLAN)
        x=t.arange(batch*length).reshape(batch,length)%6
        noise=e.Noise(['budget|%d'%j for j in range(batch)])
        begin=perf_counter()
        for _ in range(3*length):
            noise.step([True]*batch,length+1,64,'cpu')
        rng=perf_counter()-begin
        begin=perf_counter()
        pred=e.predict(w,x,'budget',0)
        forward=perf_counter()-begin
        begin=perf_counter()
        for L in (32,32,64,128):
            for dt,q in [(e.BF,True),(e.FP,True),(e.DP,True),(e.FP,False),(e.DP,False)]:
                e.Loop(e.cast(w,dt,q),t.arange(batch*L).reshape(batch,L)%6).run(L)
        replay=(perf_counter()-begin)/4
        begin=perf_counter()
        packed=job.compressed(pred)
        serial=perf_counter()-begin
        # Assume all new batches have maximal length. Allow overhead for audit,
        # transfers, checkpoints, stream reconstruction, aggregation and scoring.
        batches=n//batch
        # Bound concurrent live tensors in units of one full double attention matrix.
        # 15 residuals, 8 embeddings, 2 donor addresses, temporary intermediates
        # and allocator/kernel workspace allowance. Historical graphs run serially.
        attention=batch*4*(length+1)**2*8
        peak=128*attention+512*2**20
        # Full uncompressed prediction JSON projected with per-condition scores,
        # base64 expansion and room for historical records and summary tables.
        evidence=(len(inp.canon(pred))*4//3+batch*len(CONDITIONS)*6+4096)*batches+16*2**20
        return dict(kind='synthetic CPU extrapolation, not GPU measurements',
            machine=platform.machine(),torch=str(t.__version__),numpy=np.__version__,
            batch=batch,conditions=len(CONDITIONS),units=n*len(CONDITIONS),batches=batches,
            measured_seconds=dict(noise=rng,forward=forward,historical_mean=replay,compression=serial),
            measured_compressed_batch_bytes=len(packed),projected_noise_seconds=rng*batches,
            projected_total_seconds=(forward+replay+serial)*batches*1.5+300,
            projected_tensor_bytes=peak,projected_evidence_bytes=evidence)
    finally:
        t.set_num_threads(old)

def gate(report):
    assert report['units']==6*2*1024*16
    assert report['projected_noise_seconds']<=600
    assert report['projected_total_seconds']<=10800
    assert report['projected_tensor_bytes']<=4*2**30
    assert report['projected_evidence_bytes']<=256*2**20

if __name__=='__main__':
    result=estimate()
    inp.atomic(Path(__file__).with_name('budget.json'),result)
    print(result)
    gate(result)

"""CPU-only shape accounting. CUDA allocator and library workspaces are measured on compute."""
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'gpu_payload'))
import torch as t
import gpu_job as job
from inputs import ROOT,PLAN,SPEC,UNITS,canon,code,atomic,require,sample,rng
from decoder import initial
from interventions import predict

def main():
    t.set_num_threads(1)
    job.configure()
    param=sum(v.numel() for v in initial('budget').values())
    saved={}
    with TemporaryDirectory() as folder:
        for arm in ('A2','A3'):
            sizes=[]
            def pack(v):
                sizes.append(v.untyped_storage().nbytes())
                return v
            with t.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
                w,_=job.train(Path(folder)/arm,{},'budget',arm,'cpu',steps=1,interval=1)
            saved[arm]=sum(sizes)
    sizes={}
    for split in PLAN:
        rows=sample(rng('budget'+split),64,int(split[5:]),[6],set())
        data=predict(w,job.tokens(rows,'cpu'),['budget:%d'%i for i in range(64)])
        sizes[split]=dict(json_bytes=len(canon(data)),encoded_bytes=len(job.compress(data)))
    # Charge saved storage in full, even when reused by autograd. Reserve
    # 16 full parameter buffers and 32 transient FFN-sized buffers for training.
    train=max(saved.values())+16*param*4+32*256*25*512*4
    # Evaluation runs arms serially, holding <=3 stacks of attention, with
    # 128 transient buffers at max(FFN, score, writeback) size and 16 weight sets.
    evaluate=16*param*8+3*6*64*4*33*33*8+128*64*33*512*8
    batches=len(UNITS[0])*2*sum(n//64 for n in PLAN.values())
    # zlib compressBound + base64. Allow 4 additional characters per example
    # per arm for nulls and 64 for variable-length state identifiers.
    raw=max(x['json_bytes'] for x in sizes.values())+64*11*68
    bound=raw+(raw>>12)+(raw>>14)+(raw>>25)+13
    # Each changed example fits in 4096 bytes, 16 MiB for fixed summaries/index.
    evidence=batches*(4*((bound+2)//3)+64*4096)+16*2**20
    payload=sum(p.stat().st_size for p in ROOT.iterdir() if p.is_file())
    report=dict(spec_sha256=SPEC,code=code(),device='cpu',parameters=param,
        saved_storage_bytes=saved,train_tensor_envelope_bytes=train,eval_tensor_envelope_bytes=evaluate,
        fixture_batches=sizes,batches_per_shard=batches,evidence_envelope_bytes=evidence,
        payload_bytes=payload,torch=str(t.__version__),cuda_measured=False)
    require(max(train,evaluate)<=4*2**30 and max(evidence,payload)<=256*2**20,str(report))
    atomic(HERE/'budget.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()

"""Optional end-to-end CPU rehearsal of the T98 evaluation workload."""
import sys
from pathlib import Path
import tempfile
import time
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'gpu_payload'))
from gpu_job import (fixture,trainer,train_step,run_eval,configure,Store,Budget,encode,sha,
                     sources,atomic,unpack,disk,weights)
import torch as t

def main():
    configure()
    t.set_num_threads(1)
    dev,seen = fixture()
    data = dict(zip(('calib','id','ood64','ood128'),[dev['dev_budget_L%d'%i] for i in (32,32,64,128)]))
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp),dict(dev_only=True))
        budget = Budget(store)
        w,opt,stream = trainer(800101,'cpu',seen)
        train_step(w,opt,'A3',dev['dev_smoke'],16,1)
        start = time.monotonic()
        def evaluate():
            return run_eval(w,data,store,budget,'dev-replay','A3',True)
        record = evaluate()
        elapsed = time.monotonic()-start
        raw = encode(record)
        assert raw==encode(evaluate())
        coverage = [len(unpack(chunk)) for chunk in record['audit_chunks']]
        assert sum(coverage)==256
        result = dict(device='cpu',synthetic_only=True,sources=sources(),seconds=elapsed,
                      rehearsal_sha256=sha(raw),arm_bytes=len(raw),chunk_sizes=coverage,
                      checkpoint_bytes=disk(store.path),cache_identical=True,
                      calibration=record['calib']['band'],master=weights(w),
                      baseline_sizes={k:{n:len(rows) for n,rows in v.items()} for k,v in record['base'].items()})
        atomic(HERE/'dev_replay.json',encode(result))
        print(result['seconds'],result['arm_bytes'],coverage)
if __name__=='__main__':
    main()

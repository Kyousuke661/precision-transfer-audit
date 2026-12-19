"""Compare all token logits and every recurrent block output, batch by batch."""
from prepare import model, TASK, source_path, steps
from explicit_attention import forward, RoundTrip
from gpu_payload import data, gpu_job
import torch
from pathlib import Path

OUT = data.HERE.parent


@torch.inference_mode()
def compare(inputs, seed, dtype):
    info, weights, freq, samples = inputs
    ids, labels = samples[seed]
    dt = data.DTYPES[dtype]
    sd, stats = data.cast(weights['native'],dt)
    net = model(TASK,'looped').eval().to(dtype=dt)
    net.load_state_dict(sd, strict=True)
    assert torch.equal(net.freq, freq.to(dt))
    native, manual, diffs = [], [], []
    trace = []
    for block in net.blocks:
        block.register_forward_hook(lambda module, args, output: trace.append(output))
    for x in ids.split(10):
        trace.clear()
        ref = net(x, steps(64))
        other = []
        y = forward(x,sd,net.freq,RoundTrip('none'),trace=other)
        assert len(trace)==len(other)==64
        diffs.append(torch.stack([(a-b).abs().amax() for a,b in zip(trace,other)]))
        native.append(ref)
        manual.append(y)
    a,b = torch.cat(native),torch.cat(manual)
    return dict(circuit_id=info['circuit_id'], seed=seed, dtype=dtype, weights=stats,
                input_sha256=info['samples'][str(seed)], max_abs_diff=float((a-b).abs().max()),
                block_max_abs_diff=torch.stack(diffs).amax(0).tolist(),
                prediction_matches=int((a[:,-1].argmax(-1)==b[:,-1].argmax(-1)).sum()),
                native=gpu_job.measure(a[:,-1],labels), eager=gpu_job.measure(b[:,-1],labels))


def verify(out=OUT):
    torch.set_num_threads(4)
    env = gpu_job.environment('cpu')
    results = {}
    for shard in range(2):
        inputs = data.load(shard)
        for seed in data.SEEDS:
            for dtype in ('fp32','fp64'):
                key = 'native_compare_%d_%d_%s'%(shard,seed,dtype)
                identity = dict(env=env,key=key,model=data.sha(source_path()),code=data.sha(Path(__file__)))
                results[key] = gpu_job.checkpoint(out/'checkpoints'/(key+'.json'),identity,
                                                  lambda:compare(inputs,seed,dtype))
    data.atomic(out/'native_equivalence.json',results)
    return results


if __name__=='__main__':
    verify()

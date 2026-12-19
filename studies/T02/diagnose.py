"""Post hoc CPU checks for constant predictions and large MLP round-trip errors."""
from pathlib import Path
import json
import torch
from gpu_payload import data, gpu_job
from explicit_attention import forward, RoundTrip

OUT = data.HERE.parent


class Probe(RoundTrip):
    def __init__(self, site):
        super().__init__(site)
        self.rows = []
        self.values = []

    def __call__(self,name,x):
        result = super().__call__(name,x)
        if name=='softmax_weights' and not self.rows:
            # Only head zero has nonzero V. Use the first block of the first batch.
            for a in (x,result):
                delta = a[:,0].sum(-1)-1
                self.rows.append(dict(min=float(delta.min()),max=float(delta.max()),
                                      positive=int((delta>0).sum()),count=delta.numel()))
        if name=='attn_agg_output':
            self.values.append(result[...,:6].abs().amax())
        return result


@torch.inference_mode()
def probe(inputs,seed,site):
    info,weights,freq,samples = inputs
    ids,labels = samples[seed]
    sd = data.cast(weights[24],torch.double)[0]
    hook = Probe(site)
    y = torch.cat([forward(x,sd,freq.double(),hook)[:,-1,:].clone() for x in ids.split(10)])
    peak = torch.stack(hook.values).reshape(-1,64).amax(0)
    result = gpu_job.measure(y,labels)
    maxima = y.amax(-1,keepdim=True)
    result.update(circuit_id=info['circuit_id'],seed=seed,site=site,
                  input_sha256=info['samples'][str(seed)], first_batch_row_sum_minus_one_before_after=hook.rows,
                  peak_abs_active_aggregate_by_block=peak.tolist(),
                  tied_for_max=int((y.eq(maxima).sum(-1)>1).sum()),
                  max_abs_final_logit=float(y.abs().amax()), first_logits=y[0].tolist(),
                  distinct_predictions=sorted(set(result['predictions'])))
    return result


def main():
    torch.set_num_threads(4)
    results = {}
    for shard in range(2):
        inputs = data.load(shard)
        for seed in data.SEEDS:
            for site in ('softmax_weights','mlp_output','attn_agg_output'):
                unit = 'cpu_%d_%d_24_%s_eager_fp64'%(shard,seed,site)
                base = OUT/'checkpoints'/(unit+'.json')
                ident = dict(unit=unit,env=gpu_job.environment('cpu'),code=data.sha(Path(__file__)),base=data.sha(base))
                r = gpu_job.checkpoint(OUT/'checkpoints'/('probe_'+unit+'.json'),ident,
                                       lambda:probe(inputs,seed,site))
                ref = json.loads(base.read_text())['result']
                assert all(ref[key]==r[key] for key in ('predictions','expected','all_zero_logits','nonfinite','correct'))
                results[unit] = r
    data.atomic(OUT/'site_diagnostics.json',results)


if __name__=='__main__':
    main()

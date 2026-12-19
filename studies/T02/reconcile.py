"""Read-only reconciliation of the sealed compute run against the CPU experiment."""
import json
from collections import Counter
from gpu_payload import data, gpu_job
from prepare import ROOT, REVIEW, SPEC, source_path

OUT = data.HERE.parent
JOB = '870a5f70c97e60eed19b1a48717f982a7bbbcd3ac6fc2eb596c4e9fdd9ac7ff6'
BASE = OUT/'compute'/JOB


def read(path):
    def unique(items):
        assert len(dict(items)) == len(items), path
        return dict(items)
    obj = json.loads(path.read_text(),object_pairs_hook=unique)
    data.encode(obj)
    return obj


def check_shard(doc, index, planned, runtime, files):
    assert doc['device']=='cuda' and doc['shard']==index
    assert len(doc['units'])==len(planned)==len(set(planned))
    assert set(doc['units'])==set(doc['metrics'])==set(planned)
    env = doc['environment']
    assert env['device']=='cuda' and env['gpu']==runtime['name']
    assert env['sources']=={k:v for k,v in files.items() if k.endswith('.py')}
    assert env['manifest']==files['manifest.json']
    assert all(env[k]==runtime[k] for k in ('cuda','torch'))
    assert env['tf32'] is False and env['reduced_precision_reduction'] is False
    assert runtime['peak_allocated']>0


def check_row(r,case,info,expected,stats,device):
    _,seed,gap,site,backend,dtype = case
    assert (r['circuit_id'],r['seed'],r['gamma'],r['site'],r['backend'],r['dtype']) == (
        info['circuit_id'],seed,gap,site,device+'_'+backend,dtype)
    assert r['input_sha256']==info['samples'][str(seed)] and r['weights']==stats
    assert r['requested_n']==len(expected)==200 and r['L']==64
    if r['status']=='unsupported':
        assert backend=='flash_sdpa' and dtype in ('fp32','fp64')
        assert r['n']==0 and not r['operators'] and 'No available kernel' in r['error']
        assert r['all_zero_logits'] is None and r['nonfinite'] is None
        return
    assert r['status']=='measured' and r['output_dtype']==str(data.DTYPES[dtype])
    assert r['n']==len(r['predictions'])==len(expected) and r['expected']==expected
    assert all(-1<=p<6 for p in r['predictions'])
    assert r['predictions'].count(-1)==r['nonfinite']<=r['nonfinite_elements']
    assert 0<=r['all_zero_logits']<=r['predictions'].count(0)
    assert r['per_example_correct']==[a==b for a,b in zip(r['predictions'],expected)]
    assert r['correct']==sum(r['per_example_correct'])
    if backend=='eager':
        assert r['operators']==['matmul','softmax','matmul'] and r['softmax_dtype']==dtype
    else:
        op = dict(math_sdpa='attention_math',flash_sdpa='flash_attention',
                  sdpa='flash_attention_for_cpu')[backend]
        assert [x for x in r['operators'] if x.startswith('aten::_scaled_dot_product')]==[
            'aten::_scaled_dot_product_'+op]
    hook = r['rounding']
    assert hook['site']==('none' if site in ('curve','native') else site)
    assert hook['calls']==(0 if hook['site']=='none' else 64*(r['n']//10))
    if hook['calls']:
        assert hook['fraction']==hook['changed']/hook['elements']
    if site=='irrelevant_channels_only':
        assert hook['protected_state_max_abs_diff']==0


def reconcile(cpu):
    audit = read(OUT/'stage1_audit.json')
    receipt = read(BASE/'receipt.json')
    request = receipt['request']
    files = {p.name:data.sha(p) for p in data.HERE.iterdir()}
    manifest = read(data.HERE/'manifest.json')
    assert request['files']==files==audit['payload_sha256']
    assert request['task']=='T02' and request['shards']==2 and receipt['key']==JOB
    assert set(receipt['shards'])=={'0','1'}
    assert request['spec']==manifest['spec_sha256']==data.sha(SPEC)==read(
        SPEC.parents[1]/'protocol/frozen_inputs.json')['specs'][str(SPEC.relative_to(ROOT))]
    assert manifest['model_sha256']==data.sha(source_path())
    assert manifest['prepare_sha256']==data.sha(OUT/'prepare.py')
    sources = dict(audit['sources'])
    assert all(data.sha(ROOT/k)==v for k,v in sources.items())
    census = read(ROOT/'upgrade_experiment_results.json')['phase1b']['unmasking']['circuits']
    review = read(REVIEW/'execution_summary.json')
    gpu, environments, provenance = {}, {}, {}
    for i in range(2):
        meta = receipt['shards'][str(i)]
        assert (meta['host'],meta['shard'],meta['state'],meta['exit_code'],meta['job'])==('compute',i,'done',0,JOB)
        path = BASE/('shard-%d'%i)/'results.json'
        assert meta['files']=={'results.json':data.sha(path)}
        doc = read(path)
        planned = audit['jobs'][str(i)]['units']
        assert planned==['cuda_'+'_'.join(map(str,c)) for c in gpu_job.plan(i,'cuda')]
        check_shard(doc,i,planned,meta['runtime'],files)
        assert gpu.keys().isdisjoint(planned)
        environments[str(i)] = dict(host=meta['host'],driver=meta['card']['driver'],**doc['environment'])
        info,weights,_,samples = data.load(i)
        writer = info['writer']
        raw = data.sha(ROOT/info['source'])
        assert raw==info['archive_sha256']==review[writer]['split']['weight_sha256']
        sources[info['source']] = raw
        digest = data.digest(weights[24])
        assert digest==census[writer]['conditions']['gap_24']['fp32']['identity']['weight_sha256']
        checks = {}
        for p in sorted((REVIEW/'checks').glob(writer+'_*.json')):
            if not p.name.startswith((writer+'_gap24_',writer+'_native_')):
                continue
            ident = read(p)['identity']
            if ident['condition'] not in ('native','gap24'):
                continue
            sources[str(p.relative_to(ROOT))] = data.sha(p)
            if ident['condition']=='gap24':
                assert ident['writer']==writer and ident['weight_fp32_sha256']==digest
                checks[p.name] = digest
        assert checks==info['checks'] and checks
        provenance[writer] = dict(archive_sha256=raw,gap24_fp32_sha256=digest,checks=checks)
        casts = {(g,d):data.cast(w,t)[1] for g,w in weights.items() for d,t in data.DTYPES.items()}
        for device,records in [('cpu',cpu),('cuda',doc['metrics'])]:
            for case in gpu_job.plan(i,device):
                _,seed,g,site,backend,d = case
                key = device+'_'+'_'.join(map(str,case))
                check_row(records[key],case,info,samples[seed][1].tolist(),casts[g,d],device)
        gpu.update(doc['metrics'])
    comparisons = {}
    for key,r in {**cpu,**gpu}.items():
        if not r['n'] or r['backend']=='cpu_eager':
            continue
        device,kind = r['backend'].split('_',1)
        ref = key.replace('_'+kind+'_','_eager_') if kind!='eager' else 'cpu'+key[4:]
        a = (gpu if ref.startswith('cuda') else cpu)[ref]
        assert a['weights']==r['weights'] and a['expected']==r['expected']
        name = a['backend']+' vs '+r['backend']
        block = comparisons.setdefault(name,dict(pairs=0,differences=[]))
        block['pairs']+=1
        indices = [j for j,(x,y) in enumerate(zip(a['predictions'],r['predictions'])) if x!=y]
        counts = {k:[a[k],r[k]] for k in ('all_zero_logits','nonfinite','correct') if a[k]!=r[k]}
        if indices or counts:
            block['differences'].append(dict(left=ref,right=key,indices=indices,counts=counts))
    good = [r for r in gpu.values() if r['n']]
    totals = dict(planned=len(gpu),measured=len(good),nonfinite=sum(r['nonfinite'] for r in good),
                  measured_by_path=Counter(r['backend']+'_'+r['dtype'] for r in good),
                  unsupported=Counter(r['backend']+'_'+r['dtype'] for r in gpu.values() if not r['n']))
    return dict(job=JOB,environments=environments,totals=totals,comparisons=comparisons,
                provenance=provenance,sources=sources,records=gpu)

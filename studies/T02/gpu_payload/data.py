import hashlib
import json
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
GAPS = (4, 6, 8, 12, 16, 18, 24, 34, 38, 42)
DTYPES = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32, fp64=torch.float64)
SEEDS = (42, 20261212)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(encode(obj))
    tmp.replace(path)


def digest(sd):
    h = hashlib.sha256()
    for key, value in sorted(sd.items()):
        t = value.detach().cpu().contiguous()
        for label in (key, str(t.dtype), str(tuple(t.shape))):
            h.update(label.encode()+b'\0')
        h.update(bytes(t.view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


def cast(sd, dtype):
    out = {k: v.to(dtype) for k, v in sd.items()}
    errors = [(v.double()-sd[k].double()).abs().max().item() for k, v in out.items()]
    return out, dict(sha256=digest(out), max_abs_error=max(errors) if max(errors)<float('inf') else None,
                     nonfinite=sum(int((~v.isfinite()).sum()) for v in out.values()),
                     overflow=sum(int(v.isinf().sum()) for v in out.values()))


def load(shard):
    info = json.loads((HERE/'manifest.json').read_text())['chains'][shard]
    path = HERE/info['file']
    assert sha(path) == info['export_sha256']
    doc = json.loads(path.read_text())
    native = {k: torch.tensor(v, dtype=torch.float32) for k,v in doc['native'].items()}
    freq = torch.tensor(doc['freq'], dtype=torch.float32)
    assert digest(native) == info['native'] and digest({'freq':freq}) == info['freq_sha256']
    weights = {'native': native}
    for g in GAPS:
        sd = dict(native)
        for key, value in doc['keys'][str(g)].items():
            sd[key] = torch.tensor(value, dtype=torch.float32)
        assert digest(sd) == info['gaps'][str(g)]['fp32']['sha256']
        weights[g] = sd
    samples = {}
    for seed in SEEDS:
        path = HERE/('samples_%d.json' % seed)
        assert sha(path) == info['samples'][str(seed)]
        samples[seed] = tuple(torch.tensor(z, dtype=torch.long) for z in json.loads(path.read_text()))
    return info, weights, freq, samples

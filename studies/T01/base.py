import hashlib, json, os, sys, platform
from pathlib import Path
import torch
D=Path(__file__).resolve().parent.relative_to(Path.cwd())
P=D.parents[1]
sys.path.insert(0,str(Path.cwd()))
from experiments_upgrade.wsp_cert import loader as ld
from common import batch_hash, groups
from src.common import SOURCES

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n')
    tmp.replace(p)

def digest(state):
    h=hashlib.sha256()
    for k,t in sorted(state.items()):
        h.update(f'{k}\0{t.dtype}\0{tuple(t.shape)}\0'.encode())
        h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

spec=next((P/'specs').glob('T01_*.md'))
assert sha(spec)==read(P/'protocol/frozen_inputs.json')['specs'][str(spec)]=='495eca940709bd016c262d4d2837e7fbcbaeea609fd6423b8a43f5efeb34b766'
def version(script):
    return dict(code=sha(Path(script)),shared=sha(Path(__file__)),spec=sha(spec),
                loader=sha(Path(ld.__file__)),models={k:sha(v) for k,v in SOURCES.items()},
                encoder=sha(Path(sys.modules['stage3src.harness'].__file__)),
                python=platform.python_version(),torch=str(torch.__version__),platform=platform.platform(),
                device='cpu',threads=torch.get_num_threads(),accelerate=os.getenv('VECLIB_MAXIMUM_THREADS'))

def frozen(row,index):
    net,path=ld.load(row,index)
    assert sha(path)==row['executed']['cpu']['artifact_sha256']
    sd=torch.load(path,map_location='cpu',weights_only=True)
    assert all(v.dtype==torch.float32 for v in sd.values()) and digest(sd)==digest(net.state_dict())
    return net,sd

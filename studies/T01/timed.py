import sys,os,time,json,subprocess,shlex
from pathlib import Path
d=Path(__file__).parent
cmd=['python3','-B',*sys.argv[2:]]
start=time.perf_counter()
r=subprocess.run(cmd,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
log=dict(cmd=shlex.join(cmd),exit_code=r.returncode,wall_seconds=time.perf_counter()-start,output=r.stdout)
p=d/(sys.argv[1]+'.log.json')
tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(log,allow_nan=False))
tmp.replace(p)
print(r.stdout[-1600:],flush=True)
sys.exit(r.returncode)

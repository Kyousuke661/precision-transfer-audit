import json,os,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
p=D/'commands.json'
args=['python3','-B',*sys.argv[1:]]
start=time.perf_counter()
run=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
record=dict(cmd=' '.join(args),exit_code=run.returncode,wall_seconds=time.perf_counter()-start,output=run.stdout)
print(record)
records=json.loads(p.read_bytes()) if p.exists() else []
tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(records+[record],ensure_ascii=False,allow_nan=False,indent=2)+'\n')
tmp.replace(p)
sys.exit(run.returncode)

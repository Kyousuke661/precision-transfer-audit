"""Time development commands from the repository root, with atomic logs."""
import os, subprocess, time, json, shlex, sys
from pathlib import Path
os.environ['PYTHONDONTWRITEBYTECODE']='1'
run=Path('experiments_upgrade/icml2027_rounding/runs/T09')
commands={'prepare':['python3','-B',str(run/'prepare.py')],
          'budget':['python3','-B',str(run/'budget.py')],
          'pytest':['python3','-B','-m','pytest','-q','-p','no:cacheprovider',str(run)],
          'integrity':['python3','-B','verification/verify_workspace_integrity.py']}
if __name__=='__main__':
    for name in sys.argv[1:] or commands:
        args=commands[name]
        start=time.monotonic()
        result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        info=dict(cmd=shlex.join(args),wall_seconds=time.monotonic()-start,exit_code=result.returncode,output=result.stdout)
        path=run/('cpu_'+name+'.json')
        path.with_suffix('.tmp').write_text(json.dumps(info,allow_nan=False))
        path.with_suffix('.tmp').replace(path)
        print(name,info['wall_seconds'],result.returncode,result.stdout[-600:],flush=True)
        result.check_returncode()

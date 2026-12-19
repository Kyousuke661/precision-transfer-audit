"""Run a development command from the repository root and retain its measured exit status."""
import os
import json
import subprocess
from pathlib import Path
import sys
import time
import hashlib
here = Path(__file__).resolve().parent
root = str(here.relative_to(Path.cwd()))
commands = {'prepare':[root+'/prepare.py'],'cpu':[root+'/dev_replay.py'],
            'tests':['-m','pytest','-q','-p','no:cacheprovider',root]}
if __name__=='__main__':
    name = sys.argv[1]
    command = ['python3','-B',*commands[name]]
    start = time.perf_counter()
    proc = subprocess.run(command,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                          MKL_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    entry = dict(cmd=' '.join(command),exit_code=proc.returncode,wall_seconds=time.perf_counter()-start,
                 output=proc.stdout,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in here.rglob('*.py')})
    out = here/('command_'+name+'.json')
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(entry,allow_nan=False,indent=2))
    temp.replace(out)
    print(proc.stdout)
    if proc.returncode:
        raise SystemExit(proc.returncode)

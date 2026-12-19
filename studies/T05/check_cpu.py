"""Record actual invocations separately from the immutable preflight manifest."""
import os
import subprocess
import time
from pathlib import Path
import json
import hashlib

root = Path('experiments_upgrade/icml2027_rounding/runs/T05')
log = root/'cpu_commands.json'
commands = [['python3','-B',str(root/'prepare_payload.py')],
            ['python3','-B','-m','pytest','-q','-p','no:cacheprovider',str(root)],
            ['python3','-B','verification/verify_workspace_integrity.py']]
rows = []
for cmd in commands:
    start = time.perf_counter()
    run = subprocess.run(cmd,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    elapsed = time.perf_counter()-start
    output = run.stdout.decode(errors='replace')
    print(output[-1200:],flush=True)
    rows.append(dict(cmd=' '.join(cmd),wall_seconds=elapsed,exit_code=run.returncode,
                     stdout_sha256=hashlib.sha256(run.stdout).hexdigest(),tail=output[-2000:]))
    temp = log.with_suffix('.tmp')
    temp.write_text(json.dumps(rows,allow_nan=False,indent=2))
    os.replace(temp,log)
    if run.returncode:
        raise SystemExit(run.returncode)

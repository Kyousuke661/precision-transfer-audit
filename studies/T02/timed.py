import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

cmd = ['python3','-B']+sys.argv[1:]
start = time.monotonic()
code = subprocess.call(cmd,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
record = dict(cmd=shlex.join(cmd),exit_code=code,wall_seconds=time.monotonic()-start)
with Path(__file__).with_name('commands.jsonl').open('a') as out:
    print(json.dumps(record,allow_nan=False),file=out)
print(record)
sys.exit(code)

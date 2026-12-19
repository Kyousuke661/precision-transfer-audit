"""Resume from matching checkpoints. Keep the original timing evidence."""
import os,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent.relative_to(Path.cwd())
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for args in [[str(d/(s+'.py'))] for s in ['conversion','mpmath_trajectory','seed_check','gap_replay','native_4dtype_sweep','analyze','diagnose']]+[
        ['-m','pytest','-q','-p','no:cacheprovider',str(d)],['verification/verify_workspace_integrity.py']]:
    subprocess.run(['python3','-B',*args],check=True,env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1') if args[0].endswith('diagnose.py') else None)

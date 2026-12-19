"""Machine-readable CPU cross-checks and immutable compute dispatch inventory."""
import json
from pathlib import Path
from gpu_payload import data, gpu_job
from prepare import SPEC, REVIEW, ROOT

OUT = data.HERE.parent


def audit():
    report = json.loads((OUT/'t02_summary.json').read_text())
    probes = json.loads((OUT/'site_diagnostics.json').read_text())
    manifest = json.loads((data.HERE/'manifest.json').read_text())
    assert data.sha(SPEC)==manifest['spec_sha256']
    files = {p.name:data.sha(p) for p in sorted(data.HERE.iterdir())}
    jobs = {}
    for shard,chain in enumerate(manifest['chains']):
        assert data.sha(ROOT/chain['source'])==chain['archive_sha256']
        jobs[shard] = dict(circuit_id=chain['circuit_id'],units=[
            'cuda_'+'_'.join(map(str,case)) for case in gpu_job.plan(shard,'cuda')])
    assert not set(jobs[0]['units']).intersection(jobs[1]['units'])
    rows = report['records']
    measured = [r for r in rows.values() if r['status']=='measured']
    controls = [r for r in report['sites'] if r['site']=='irrelevant_channels_only']
    checks = {}
    for site in gpu_job.eager.SITES:
        block = [r for r in report['sites'] if r['site']==site]
        checks[site] = {field:[r[field] for r in block] for field in
                        ('circuit_id','seed','n','correct','all_zero_logits','nonfinite')}
        checks[site]['changed'] = [r['rounding']['changed'] for r in block]
        cases = [r for r in probes.values() if r['site']==site]
        if cases:
            checks[site]['ties_by_unit'] = {k:r['tied_for_max'] for k,r in probes.items() if r['site']==site}
    result = dict(spec_sha256=data.sha(SPEC),payload_sha256=files,
        payload_bytes=sum(p.stat().st_size for p in data.HERE.iterdir()),jobs=jobs,
        sources={str(p.relative_to(ROOT)):data.sha(p) for p in
                 [REVIEW/'check_execution.py',REVIEW/'execution_summary.json',ROOT/'upgrade_experiment_results.json',
                  ROOT/'experiments_upgrade/phase1b_task3.py']},
        cpu=dict(measured_conditions=len(measured),unsupported=[k for k,r in rows.items() if r['status']!='measured'],
                 nonfinite_total=sum(r['nonfinite'] for r in measured),sites=checks,
                 control_noop=all(r['rounding']['changed']==0 for r in controls),
                 native_groups=len(report['native']),
                 native_max_error=max(r['max_abs_diff'] for r in report['native'].values()),
                 reference_discrepancies=len(report['discrepancies']),
                 tests=len(report['mcnemar']),inversions=len(report['inversion_points']),
                 kernel_pairs=len(report['kernel_comparison']),
                 kernel_disagreements=[r for r in report['kernel_comparison'] if r['mismatches']],
                 transitions=report['transitions']))
    data.atomic(OUT/'stage1_audit.json',result)
    print(json.dumps(result['cpu'],indent=2))


if __name__=='__main__':
    audit()

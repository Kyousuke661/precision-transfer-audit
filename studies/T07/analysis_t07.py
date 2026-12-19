"""Deterministic paired analysis. All indices are zero-based within split."""
from collections import Counter
from itertools import product
from pathlib import Path

def summarize(r,dev,ev,groups,m):
    passed=[x['B00'] for x in dev[:60] if x['B00']['S_term']]
    peak=max((x['peak'] for x in passed),default=0.)
    calibrated=len(passed)>=.95*60 and 0<peak<float('inf') and all(x['finite'] for x in passed)
    na='uncalibratable'
    calibration=dict(correct=len(passed),total=60,M_id=peak if calibrated else na,
                     bound=2*peak if calibrated else na)
    fidelity={}
    for split,rows in [('dev',dev),('eval',ev)]:
        comps=[]
        for i,x in enumerate(rows):
            assert all(z['input_fp']==r.fp(groups[split][i]) for z in x.values())
            comps.append(dict(r.fidelity(x),trig_max_abs_diff=x['B10_rope_trig16']['trig_max_abs_diff'],
                              trig_bitwise=x['B10_rope_trig16']['trig_bitwise']))
            for a in r.ARMS[2:]:
                z=x[a]
                z['B_amp']=z['F_explicit'] and z['peak']<=2*peak if calibrated else na
                z['S_amp']=z['S_term'] and z['B_amp'] if calibrated else na
        fidelity[split]=comps
    for a in ('explicit_fp16','L_on'):
        fidelity[a+'_matches_native_fp16']=all(c[a]['F_out'] and c[a]['S_term']
            for c in fidelity['dev']+fidelity['eval'])
    fidelity['native_necessity_claim_allowed']=False
    native=['native_both_fail','native_reverse','native_inv','native_both_pass']
    bins=sorted({r.bucket(*v) for v in product((False,True),repeat=6)})
    counts=lambda vals,keys:{k:vals.count(k) for k in keys}
    classes=[]
    labels=[]
    for i,x in enumerate(ev):
        def assign(endpoint):
            return r.bucket(*(x[a][endpoint] for a in ('B00','B10','B01','B11')),
                            x['B01']['count']>0,x['B10']['forward_delta'])
        name=native[2*x['native_fp16']['S_term']+x['native_fp64']['S_term']]
        event=assign('S_term') if name=='native_inv' else None
        ident=name=='native_inv' and not x['B00']['S_term']
        on,off=x['L_on'],x['L_off']
        label,reason=r.undo(on['F_explicit'] and on['S_term'],on['count'],off['F_explicit'],
                            off['S_term'],off.get('boundary_diff_nonzero'))
        labels.append(label)
        classes.append(dict(index=i,input_fp=x['B00']['input_fp'],native=name,event=event,
            inconsistent=x['B00']['S_term']!=x['native_fp64']['S_term'],
            inv_explicit_identifiable=ident,amp_event=assign('S_amp') if ident and calibrated else None,
            undo=label,reason=reason,off_B_amp=off['B_amp']))
    events=[c['event'] for c in classes if c['event']]
    test=r.primary(events)
    scopes=dict(all=list(range(len(ev))),native_inv=[c['index'] for c in classes if c['event']],
        inv_explicit_identifiable=[c['index'] for c in classes if c['inv_explicit_identifiable']],
        e_run_pure=[c['index'] for c in classes if c['event']=='e_run_pure'])
    cls=dict(rows=classes,native=counts([c['native'] for c in classes],native),
        b00_disagreements=counts([c['native'] for c in classes if c['inconsistent']],native),
        inversion_buckets=counts(events,bins),denominators={k:len(v) for k,v in scopes.items()},
        amp_buckets=counts([c['amp_event'] for c in classes],bins) if calibrated else na)
    assert sum(cls['inversion_buckets'].values())==len(events)==cls['native']['native_inv']
    domain=['undo_absorbed','undo_propagated_survives','undo_propagated_breaks','undo_undeterminable']
    undo=dict(matched_graph_universal_necessity=r.verdict(labels),native_necessity_claim_allowed=False,
              U_undo=sum(v in domain for v in labels),reasons=dict(Counter(c['reason'] for c in classes if c['reason'])))
    static={}
    donors={}
    ce={}
    withdraw={}
    states=['no_eligible','eligible_but_unidentifiable','identifiable_no_recovery','identifiable_recovered']
    def total(ids,condition):
        return sum(bool(condition(ev[i])) for i in ids)
    for scope,ids in scopes.items():
        undo[scope]=counts([labels[i] for i in ids],domain+['undo_bg_fail','undo_zero_delta'])
        static[scope]={}
        donors[scope]={}
        for a in r.ARMS:
            arm=dict(n=len(ids),S_term=total(ids,lambda x:x[a]['S_term']),
                     nonfinite_output=total(ids,lambda x:not x[a]['F_out']),
                     all_zero=total(ids,lambda x:x[a]['all_zero_final_logits']),
                     tie=total(ids,lambda x:x[a]['tie_flag']),zero_hit=total(ids,lambda x:x[a]['zero_exact_hit']))
            if a in r.ARMS[2:]:
                arm.update(nonfinite=total(ids,lambda x:not x[a]['F_explicit']),
                           displaced=total(ids,lambda x:x[a]['count']>0),
                           S_amp=total(ids,lambda x:x[a]['S_amp']) if calibrated else na,
                           exceeds_bound=total(ids,lambda x:x[a]['peak']>2*peak) if calibrated else na,
                           successful_outside=total(ids,lambda x:x[a]['S_term'] and not x[a]['B_amp']) if calibrated else na)
            if a in r.DONORS:
                arm.update(no_addr_divergence=total(ids,lambda x:not x[a]['addr_diff_donor_B00']),
                           donor_nonfinite=total(ids,lambda x:x[a]['donor_nonfinite']),
                           finite_recoveries=total(ids,lambda x:not x['B00']['S_term'] and x[a]['S_term']
                                                   and x[a]['finite'] and not x[a]['donor_nonfinite']))
                donors[scope][a]=arm
            static[scope][a]=arm
        if scope not in ('inv_explicit_identifiable','e_run_pure'):
            continue
        ce[scope]={}
        for a in r.CE:
            table={}
            for endpoint in ('S_term','S_amp'):
                if endpoint=='S_amp' and not calibrated:
                    table[endpoint]=na
                    continue
                vals=[]
                for i in ids:
                    z=ev[i][a]
                    val=r.state(True,z['identifiable'],z['F_explicit'] and z[endpoint])
                    vals.append(val)
                    z[endpoint+'_state']=val
                table[endpoint]=dict(counts(vals,states),n=len(ids),status='no_eligible' if not ids else 'observed')
            if a==r.CE[-1]:
                withdraw[scope]=table
            else:
                ce[scope][a]=table
    errors={}
    for a in r.ARMS:
        errors[a]={key:[i for i,x in enumerate(ev) if fn(x[a])] for key,fn in {
            'failure':lambda z:not z['S_term'],'tie':lambda z:z['tie_flag'],
            'nonfinite':lambda z:not z['F_out'] or z['F_explicit'] is False,
            'outside_success':lambda z:z['S_term'] and z['B_amp'] is False,
            'partial_split_descriptive':lambda z:a==r.CE[0] and z.get('first_error') is not None,
            'unidentifiable':lambda z:z.get('identifiable') is False}.items()}
    ids={s:list(map(r.fp,xs)) for s,xs in groups.items()}
    hist=set(sum([d['input_sha256'] for d in m['splits'].values()],[]))
    iso={s:dict(n=len(v),distinct=len(set(v)),historic_overlap=len(hist.intersection(v)),fingerprints=v)
         for s,v in ids.items()}
    iso['cross_overlap']=len(set(ids['dev']).intersection(ids['eval']))
    return dict(provenance=dict(r.read(r.D/'lock.json'),circuit=m['circuit'],converted=m['converted'],
        analysis_sha256=r.sha(Path(__file__).read_bytes()),terminal_supervision_only=True,
        seeds=dict(dev=70001,eval=70101),native_sdpa_internal_accumulation=r.UNKNOWN,
        native_necessity_claim_allowed=False,nonblind=True,static_B01_same_graph_parameters_as_B00=True),
        isolation_audit=iso,fidelity_and_rope_boundary=fidelity,calibration=calibration,
        example_classification=cls,primary_test=test,matched_undo_4way=undo,
        static_and_rope_split=static,address_donor_sufficiency=donors,counterexamples_4state=ce,
        withdrawal_4state=withdraw,raw_examples=dict(dev=dev,eval=ev),failures_and_counterexamples=errors,
        decision_outcome=dict(primary=test['decision'],undo=r.verdict(labels),native_necessity_claim_allowed=False,
        scope='Single circuit, finite terminal supervision, CPU. Donor sufficiency only. No training or real arithmetic guarantee.'))

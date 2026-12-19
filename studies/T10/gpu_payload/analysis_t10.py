"""All inference is conditional on the shared finite input pool."""
from collections import Counter
import math
from inputs import require,truth,tag
from interventions import (ARMS,PRIMARY,MODES,SITE,STATES,N,E,P,B,M,I,H,D,O,F,C,A,
                           OK,NF,ZERO,PRE,DEG,TARGET,UNAVAILABLE,classify)

CELLS=[format(i,'03b') for i in range(8)]
BAD_PRIMARY='INVALID_INCOMPLETE_PRIMARY_DATA'
BAD_CONTROL='INVALID_INCOMPLETE_CONTROL_DATA'

def check_sites(strings,n,width):
    require(len(strings)==n and all(len(s)==6*width and set(s)<=set('1234567') for s in strings),BAD_CONTROL)
    return Counter(''.join(strings))

def score_all(inputs,units,blobs,unpack,bs=64,bucket=7):
    prefixes=[tuple(row[:8]) for rows in inputs.values() for row in rows]
    require(len(set(prefixes))==len(prefixes) and all(tag(row)==bucket for row in prefixes),"prefix leakage")
    records=[]
    audit={m:Counter() for m in set(MODES.values())}
    closed=Counter()
    seen=set()
    for split,rows in inputs.items():
        labels=[''.join(map(str,row)) for row in truth(rows)]
        width=len(rows[0])+1
        for seed in units:
            for arm in ('A2','A3'):
                for start in range(0,len(rows),bs):
                    key='%s/%s/%s/batch_%02d.json'%(seed,arm,split,start//bs)
                    require(key in blobs,BAD_PRIMARY)
                    seen.add(key)
                    batch=unpack(blobs[key])
                    n=min(bs,len(rows)-start)
                    for c in PRIMARY+ARMS:
                        error=BAD_PRIMARY if c in PRIMARY else BAD_CONTROL
                        require(c in batch and len(batch[c].get('pred',[]))==n,error)
                    require(A in batch and set(batch[A]['sites'])==set(audit),BAD_CONTROL)
                    for mode,strings in batch[A]['sites'].items():
                        audit[mode].update(check_sites(strings,n,width))
                    for c,m in MODES.items():
                        closed.update(check_sites(batch[c]['sites'][m],n,width))
                    for j in range(n):
                        y=labels[start+j]
                        scores,states,positions={},{},{}
                        for c in ARMS:
                            r=batch[c]
                            s=r['pred'][j]
                            state=r['state'][j]
                            states[c]=state
                            if c in ARMS[5:]:
                                require(len(r['pre'][j])==6 and set(r['pre'][j])<=set('01'),BAD_CONTROL)
                                require(classify(c,r,j,width)==(state,r['real_bf16_overflow'][j]),BAD_CONTROL)
                            if s is None:
                                require(c not in PRIMARY,BAD_PRIMARY)
                                require(state in (TARGET,UNAVAILABLE),BAD_CONTROL)
                                scores[c]=None
                                continue
                            require(len(s)==len(y) and set(s)<=set('012345TX') and state not in (TARGET,UNAVAILABLE),
                                    BAD_PRIMARY if c in PRIMARY else BAD_CONTROL)
                            if c in ARMS[:5]:
                                require(state==('baseline_nonfinite' if 'X' in s else 'baseline_finite'))
                            scores[c]=int(s==y and state!=NF)
                            positions[c]=(sum(a==b for a,b in zip(s,y)),len(s),s.count('T'),s.count('X'))
                        route=[v[j] for v in batch[C]['route']]
                        require(len(route)==3 and all(len(s)==6 and s[0]=='0' and set(s)<=set('01') for s in route))
                        require(all((v=='1')==(l>=2 and u=='0' and r=='1')
                                    for l,(u,r,v) in enumerate(zip(*route))))
                        records.append(dict(seed=seed,arm=arm,stratum=split,idx=start+j,prefix_leakage=int(tag(rows[start+j])!=bucket),scores=scores,
                            states=states,positions=positions,cell=''.join(str(scores[c]) for c in PRIMARY),
                            route=route,diverged_realign='1' in route[2],replacement_layers=route[1].count('1'),
                            overflow=sum(batch[c]['real_bf16_overflow'][j] for c in MODES),
                            mismatch=int(batch[N]['pred'][j]!=batch[E]['pred'][j])))
    require(seen==set(blobs))
    def named(counts):
        return {k:counts[str(i)] for i,k in enumerate(SITE)}
    return records,dict(clean={k:named(v) for k,v in audit.items()},closed=named(closed))

def eight(rows):
    counts=Counter(r['cell'] for r in rows)
    require(sum(counts[k] for k in CELLS)==len(rows),BAD_PRIMARY)
    return {k:counts[k] for k in CELLS}

def balances(e):
    r=e['101']-e['010']-e['110']
    return r,r+e['001']

def signs(values):
    v=sorted(values)
    p=sum(i>0 for i in v)
    n=sum(i<0 for i in v)
    m=n+p
    prob=min(1.,2.**(1-m)*sum(math.comb(m,k) for k in range(min(n,p)+1)))
    return dict(total=sum(v),pos=p,neg=n,zero=len(v)-m,nonzero=m,p=prob,
                median_ci=[v[2],v[9]] if len(v)==12 else None,values=values)

BRANCHES=['REJECT_SAFETY_BROKEN_BOTH','REJECT_HARM_OR_UNFAVORABLE_TRADEOFF',
    'INCONCLUSIVE_ZERO_REPAIR_OPPORTUNITY','SUPPORT_SELECTIVE_REPAIR_ZERO_HARM',
    'SUPPORT_SELECTIVE_REPAIR_BOUNDED_TRADEOFF','PARTIAL_REPAIR_ONLY_PROTECTION_UNTESTED',
    'NO_REPAIR_NEW_CORRECT_ONLY','INCONCLUSIVE_INSUFFICIENT_REPAIR_SIGNAL']

def decide(tables):
    e={k:sum(x[k] for x in tables) for k in CELLS}
    R,Dstat=[signs(list(x)) for x in zip(*(balances(v) for v in tables))]
    a,b,c,d=e['101'],e['010'],e['110'],e['001']
    err,gain,both=e['100']+a,e['011']+b,e['111']+c
    if c:
        branch=1
    elif (b and (R['total']<=0 or 4*b>a or 10*b>gain)) or R['neg']>R['pos']:
        branch=2
    elif not err and not b:
        branch=3
    elif a and R['total']>0 and R['pos']>R['neg'] and R['p']<.05:
        branch=6 if not (both and gain) else 5 if b else 4
    elif not a and d:
        branch=7
    else:
        branch=8
    pairs=dict(overall=(a+d,b+c),repair=(a,b+c),execution=(err,gain))
    flags={k:bool(x and y) for k,(x,y) in pairs.items()}
    flags['interpretation']={k:'bidirectional' if x and y else 'unidirectional' if x+y else
                             'inconclusive_zero_opportunity' for k,(x,y) in pairs.items()}
    flags['zero_opportunity']={k:x+y==0 for k,(x,y) in pairs.items()}
    return dict(branch=branch,decision=BRANCHES[branch-1],R=R,D=Dstat,O_err=err,O_gain64=gain,O_both=both,
        practical_rejection=branch<=2,new_correct_only_flag=branch==3 and d>0,
        bidirectional_tradeoff_replicated=flags,broken_both_replication='untested_zero_denominator' if not both
        else 'replicated_observed' if c else 'not_observed_zero_broken')

def fixed(d,o,f):
    if d=='U':
        return 'unid_dir'
    if d==0:
        return 'no_repro'
    if 1 in (o,f):
        return 'dir_and_ctrl'
    return 'unid_ctrl' if 'U' in (o,f) else 'dir_only_det'

def mechanisms(cases):
    n=len(cases)
    a,b,r=Counter(),Counter(),Counter()
    for i,h,d,o,f,c in cases:
        a['undetermined' if 'U' in (i,h) else 'orth_success' if h else 'dir_only']+=1
        b[fixed(d,o,f)]+=1
        b['no_repro_ctrl_success']+=int(d==0 and 1 in (o,f))
        r['undetermined' if 'U' in (d,c) else ('neither','donor_only','fixed_only','both')[2*d+c]]+=1
        r['confirmed']+=int(c==1)
        r['possible']+=int(c!=0)
    b['undetermined']=b['unid_dir']+b['unid_ctrl']
    empty='no_rescue_candidates'
    sa=empty if not n else 'non_directional_observed' if a['orth_success'] else (
        'dir_only_on_identifiable_all' if a['dir_only']==n else
        'dir_only_on_identifiable_subset' if a['dir_only'] else 'unidentifiable_all')
    sb=empty if not n else 'fixed_non_directional_observed' if b['dir_and_ctrl'] else (
        'fixed_dir_only_all_rescues' if b['dir_only_det']==n else
        'fixed_dir_only_on_identifiable_subset' if b['dir_only_det'] else
        'no_fixed_reproduction' if b['no_repro']==n else 'fixed_unidentifiable_no_dir_test')
    sr=empty if not n else 'donor_route_sufficient_observed' if r['confirmed'] else (
        'fixed_value_only_no_route_sufficiency' if r['fixed_only'] else
        'neither_sufficient_joint_retained' if r['neither'] else 'route_decomp_unidentifiable_all')
    def result(c,keys,state,ident):
        return dict({k:c[k] for k in keys.split()},state=state,identifiable=ident,candidates=n)
    free=result(a,'orth_success dir_only undetermined',sa,n-a['undetermined'])
    fix=result(b,'dir_and_ctrl dir_only_det no_repro no_repro_ctrl_success undetermined unid_ctrl unid_dir',
               sb,b['dir_only_det']+b['dir_and_ctrl'])
    route=result(r,'fixed_only donor_only both neither undetermined confirmed possible',sr,n-r['undetermined'])
    for obj,k in ((free,'dir_only'),(fix,'dir_only_det')):
        obj['dir_only_bounds']=[obj[k],obj[k]+obj['undetermined']]
    fix['dir_only_bounds'][1]-=sum(d=='U' and 1 in (o,f) for _,_,d,o,f,_ in cases)
    free['orth_success_bounds']=[a['orth_success'],a['orth_success']+a['undetermined']]
    fix['dir_and_ctrl_bounds']=[b['dir_and_ctrl'],b['dir_and_ctrl']+
        sum(d!=0 and (o!=0 or f!=0) and fixed(d,o,f) in ('unid_dir','unid_ctrl') for _,_,d,o,f,_ in cases)]
    return free,fix,route

def compare(rows,left,right):
    pairs=Counter((r['scores'][left],r['scores'][right]) for r in rows)
    loss,gain=pairs[1,0],pairs[0,1]
    return dict(left=left,right=right,loss=loss,gain=gain,flips=loss+gain,net=gain-loss,
                offset_pairs=min(loss,gain),completed=len(rows)-pairs[1,None]-pairs[0,None],
                bounds=[gain-loss-pairs[1,None],gain-loss+pairs[0,None]])

def group(rows):
    e=eight(rows)
    r,d=balances(e)
    return dict(n=len(rows),eight=e,R=r,D=d,execution=compare(rows,N,B),static=compare(rows,M,B),
                gain=e['101']+e['001'],harm=e['010']+e['110'],rescued=e['101'])

def categorize(rows,field):
    out={}
    for row in rows:
        out.setdefault(row[field],[]).append(row)
    return out

def details(rows):
    return dict(group(rows),by_seed={k:group(g) for k,g in categorize(rows,'seed').items()})

def summarize(rows,audit,training,pool_size):
    seeds=categorize(rows,'seed')
    strata=categorize(rows,'stratum')
    arms=categorize(rows,'arm')
    require(len(rows)==len(training)*2*pool_size,BAD_PRIMARY)
    by_seed={k:group(g) for k,g in seeds.items()}
    primary=decide([by_seed[s]['eight'] for s in sorted(seeds)])
    by_length={k:details(g) for k,g in strata.items()}
    by_length['new_L16+L24']=details(strata.get('new_L16',[])+strata.get('new_L24',[]))
    for values in by_length.values():
        if values['by_seed']:
            local=decide([v['eight'] for v in values['by_seed'].values()])
            for k in ('bidirectional_tradeoff_replicated','broken_both_replication'):
                values[k]=local[k]
    migration={}
    competence={}
    for seed,g in seeds.items():
        for arm,h in categorize(g,'arm').items():
            for length,sub in categorize(h,'stratum').items():
                key='/'.join((seed,arm,length))
                migration[key]=dict(group(sub),bf16_to_fp32=compare(sub,N,P),fp32_to_fp64=compare(sub,P,B),
                                    controls={c:compare(sub,B,c) for c in ARMS[5:]})
                competence[key]={}
                for c in ARMS:
                    vals=[x['positions'][c] for x in sub if c in x['positions']]
                    hits=sum(x['scores'][c]==1 for x in sub)
                    pos,total,ties,nf=map(sum,zip(*vals)) if vals else (0,0,0,0)
                    competence[key][c]=dict(correct=hits,n=len(sub),completed=len(vals),learned=2*hits>=len(sub),
                        position_correct=pos,positions=total,accuracy=pos/total if total else None,ties=ties,nonfinite=nf)
    cases=[]
    changed=[]
    for x in rows:
        if x['cell']=='101':
            case=[x['scores'][c] if x['states'][c] in (OK,NF) or
                  (c==C and x['states'][c]==ZERO) else 'U' for c in ARMS[5:]]
            cases.append(case)
            x['mechanism_codes']=dict(zip(ARMS[5:],case))
        if len(set(x['scores'].values()))>1:
            changed.append({k:v for k,v in x.items() if k!='positions'})
    free,fix,route=mechanisms(cases)
    routes=dict(shift=sum('1' in x['route'][0] for x in rows),replace=sum('1' in x['route'][1] for x in rows),
                layers=[sum(x['route'][j].count('1') for x in rows) for j in range(3)],
                harm_overlap=sum(x['cell'] in ('010','110') and x['scores'][C]==0 for x in rows))
    routes['by_layer']=[dict(shift=sum(x['route'][0][l]=='1' for x in rows),
        replace=sum(x['route'][1][l]=='1' for x in rows),realign=sum(x['route'][2][l]=='1' for x in rows))
        for l in range(6)]
    state_counts={c:dict(Counter(x['states'][c] for x in rows)) for c in ARMS}
    mech={}
    for x in rows:
        mech.setdefault(x['states'][I],[]).append(x)
    summary=dict(primary=primary,predictions=dict(P1={1:'supports_rejection',2:'supports_rejection',3:'zero_opportunity',
        4:'refuted',5:'refuted',6:'partial_untested'}.get(primary['branch'],'insufficient_signal'),
        P2=primary['bidirectional_tradeoff_replicated']),migration_comparisons=migration,eight=eight(rows),
        eight_by_mech_state={k:eight(g) for k,g in mech.items()},flips=group(rows),strata=by_length,
        by_arm={k:details(g) for k,g in arms.items()},by_seed=by_seed,changed_examples=changed,
        free_direction=free,fixed_direction=fix,value_vs_route=route,
        controls={c:compare(rows,B,c) for c in ARMS[5:]},route_shift_stats=routes,states=state_counts,audit=audit)
    result=dict(summary=summary,competence=competence)
    if len(training)==12:
        result['paper_metrics']=metrics(summary,competence,training,rows,pool_size)
    return result

def metrics(s,competence,training,rows,pool_size):
    p=s['primary']
    e=s['eight']
    a,b,r=s['free_direction'],s['fixed_direction'],s['value_vs_route']
    routes=s['route_shift_stats']
    clean=Counter()
    closed=s['audit']['closed']
    for counts in s['audit']['clean'].values():
        clean.update(counts)
    train=[v for pair in training.values() for v in pair.values()]
    states=Counter(x['states'][c] for x in rows for c in ARMS[5:])
    # Missing and prefix violations stop before scoring. Count the validated coverage.
    expected=len(training)*2*pool_size
    out=dict(SeedCount=len(training),CheckpointCount=len(train),PoolSize=pool_size,ExampleCount=len(rows),
        MissingPrimaryPairCount=expected-sum(all(c in x['scores'] for c in PRIMARY) for x in rows),
        MissingControlPairCount=expected-sum(all(c in x['scores'] for c in ARMS) for x in rows),
        MissingAuditRecordCount=clean['missing_record']+closed['missing_record'],
        PrefixLeakageCount=sum(v['prefix_leakage'] for v in train)+sum(x['prefix_leakage'] for x in rows),
        ExplicitPredictionMismatchCount=sum(x['mismatch'] for x in rows),
        ExplicitSuccessMismatchCount=sum(x['scores'][N]!=x['scores'][E] for x in rows),
        LayerZeroAttnMismatchCount=sum(any(k[0]=='1' for k in x['route'][:2]) for x in rows),
        AuditConstructionErrorCount=clean['construction_error'],AuditWritebackApplyErrorCount=clean['writeback_apply_error'],
        ClosedConstructionErrorCount=closed['construction_error'],ClosedWritebackApplyErrorCount=closed['writeback_apply_error'])
    require(not any(list(out.values())[4:]),'hard engineering gate '+str(out))
    out.update(NonfiniteTrainStepCount=sum(v['nonfinite_train_steps'] for v in train),
        WeightOverflowParamCount=sum(v['weight_overflow_params'] for v in train),
        UpgradeErrorOppCount=p['O_err'],UpgradeGainOppCount=p['O_gain64'],BothCorrectOppCount=p['O_both'],
        RescuedNativeCount=e['101'],UnrescuedNativeCount=e['100'],PreservedHighPrecCount=e['011'],
        DroppedHighPrecCount=e['010'],BothCorrectPreservedCount=e['111'],BrokenBothCount=e['110'],
        BothWrongStayedCount=e['000'],NewFromBothWrongCount=e['001'],
        ZeroDispBothCorrectPreservedCount=s['eight_by_mech_state'].get(ZERO,{}).get('111',0),
        RepairNetBalanceCount=p['R']['total'],RepairZeroSeedCount=p['R']['zero'],RepairNonzeroSeedCount=p['R']['nonzero'],
        OverallGainCount=s['flips']['gain'],OverallHarmCount=s['flips']['harm'],OverallNetDeltaCount=p['D']['total'],
        StaticFlipCount=s['flips']['static']['flips'],MasterOnlyFlipCount=s['flips']['static']['loss'],
        QuantOnlyFlipCount=s['flips']['static']['gain'],ExecutionFlipCount=s['flips']['execution']['flips'])
    for prefix,key in [('Repair','R'),('Overall','D')]:
        z=p[key]
        for name,value in zip(('PosSeedCount','NegSeedCount','SignP','SeedMedianCILow','SeedMedianCIHigh'),
                              [z['pos'],z['neg'],z['p'],*z['median_ci']]):
            out[prefix+name]=value
    for prefix,length in zip(('TrainCore','TrainEdge','Transition'),('new_L16','new_L24','new_L32')):
        out[prefix+'LearnedCkptCount']=sum(v[B]['learned'] for k,v in competence.items() if k.endswith('/'+length))
        for k in ('rescued','harm'):
            out[prefix+k.title()+'Count']=s['strata'][length][k]
    for prefix,c in zip(('FreeOrth','FixedDir','FixedOpp','FixedOrth','RouteDonor'),(H,D,O,F,C)):
        out[prefix+'NetDeltaCount']=s['controls'][c]['net']
    out.update(FreeRescueIdentifiableCount=a['identifiable'],FreeRescueOrthSuccessCount=a['orth_success'],
        FreeRescueDirOnlyCount=a['dir_only'],FreeRescueUndeterminedCount=a['undetermined'],
        FixedRescueDirIdentifiableCount=b['identifiable'],FixedRescueNoReproCount=b['no_repro'],
        FixedRescueNoReproCtrlSuccessCount=b['no_repro_ctrl_success'],FixedRescueDirAndCtrlCount=b['dir_and_ctrl'],
        FixedRescueDirOnlyDetCount=b['dir_only_det'],FixedRescueUndeterminedCount=b['undetermined'],
        FixedRescueUnidDirCount=b['unid_dir'],FixedRescueUnidCtrlCount=b['unid_ctrl'],
        RouteDonorBaseShiftCount=routes['shift'],RouteActualReplaceCount=routes['replace'],
        RouteDonorBaseShiftLayerCount=routes['layers'][0],RouteActualReplaceLayerCount=routes['layers'][1],
        RouteDivergedRealignLayerCount=routes['layers'][2],RescueRouteIdentifiableCount=r['identifiable'],
        RescueFixedValueOnlyCount=r['fixed_only'],RescueDonorRouteOnlyCount=r['donor_only'],
        RescueBothFixedRouteCount=r['both'],RescueNeitherFixedRouteCount=r['neither'],
        RescueRouteDecompUndeterminedCount=r['undetermined'],RescueDonorRouteConfirmedCount=r['confirmed'],
        RescueDonorRoutePossibleCount=r['possible'],RouteHarmOverlapCount=routes['harm_overlap'],
        ClosedIdentifiableMatchedCount=states[OK],ClosedNoActiveWritebackCount=states[ZERO],
        ClosedNonfiniteAfterWritebackCount=states[NF],ClosedRealOverflowCount=sum(x['overflow'] for x in rows),
        ClosedDegeneratePerturbationCount=states[DEG],ClosedTargetOverflowCount=states[TARGET],
        ClosedSharedPreNonfiniteCount=states[PRE],ClosedDonorUnavailableCount=states[UNAVAILABLE],
        AuditMatchedSiteCount=clean['matched_writeback'],AuditPassthroughSiteCount=clean['no_perturbation_passthrough'],
        AuditAppliedDegenerationSiteCount=clean['applied_writeback_degeneration'],
        AuditNonfiniteOrOverflowSiteCount=clean['pre_nonfinite']+clean['target_overflow'])
    return {'TransferBA'+k:v for k,v in out.items()}

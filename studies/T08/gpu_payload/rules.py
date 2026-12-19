"""Scalar decisions; missing replays stay None."""
import itertools
from collections import Counter

DET = 'ABORT_DETERMINISM_VIOLATION'
REP = 'ABORT_REPLAY_MISMATCH'
METRICS = ('S','SB_full')
BUCKETS = ('C1a_layerA_q_confounded','C1b_layerA_q_donor_unidentifiable',
           'C7_layerA_q_unrescued','C6_l_on_failed_or_zero_disp','C4_undo_absorbed',
           'C5_undo_refuted','C3_terminal_recovery_observed','C2a_non_terminal_graph_joint',
           'C2b_layerA_m_donor_unidentifiable','C2c_layerA_m_non_suff_residual')

def require(ok,error=DET):
    if not ok:
        raise RuntimeError(error)

def injection(src,base,a,h):
    if not src or not base:
        return None
    require(a or not h,REP)
    return 'effective' if h else 'absorbed' if a else 'unchanged'

def temporal(bits,early,late,ref=True):
    last,drop,e,plus,l = bits
    if last:
        label = 'T_terminal_sufficient'
    elif e or l:
        label = ('T_both_halves_each_sufficient' if e and l else
                 'T_early_only_sufficient' if e else 'T_late_only_sufficient')
    else:
        require(ref and early and late)
        label = 'T_dual_segment_joint'
    return dict(bits=bits,label=label,p2_effect='p2_drop_last_ok' if drop else 'p2_drop_last_fails',
                p4_effect=(('p4_still_fails','p4_recovers_with_last'),
                           ('p4_destroys_early','p4_preserves_early'))[e][plus])

def layer(av,qk,bf,replay,fixed,valid_bf,valid_av,valid_off,term):
    obs = bool(qk or (valid_bf and bf) or (av and valid_av and replay))
    unid = not obs and (not valid_bf or (av and not valid_av))
    clear = not (obs or unid)
    suff = bool(av and clear and valid_off and fixed)
    return dict(Conf_obs=obs,Conf_unid=unid,Conf_clear=clear,
                donor_unid=unid or (av and clear and not valid_off),
                Suff_any=suff,Term=term,Suff_cross=suff and not term,
                av_failed=not av,fixed_failed=None if fixed is None else not fixed)

def classify(q,m,on,off,dy,eff,term):
    broad = not q['Conf_obs'] and not q['donor_unid'] and on and eff
    full = broad and q['Suff_cross'] and m['Suff_cross']
    undo = on and eff and not off
    flags = (q['Conf_obs'],q['donor_unid'],not q['Suff_any'],not on or not dy,
             not eff,off,q['Term'] or term,full and undo and not term,m['donor_unid'],True)
    bucket = next(b for b,v in zip(BUCKETS,flags) if v)
    return dict(bucket=bucket,opp_broad=broad,opp_full=full,Undo_any=undo,
                Undo_cross=undo and not term,Term_B=term)

def address(f,r,wf,wr):
    out = dict(fwd=f,rev=r,wb_at_Aon=wf,wb_at_Aoff=wr)
    if f is None or r is None:
        return dict(out,label='ADDR_DONOR_INVALID',detail='only_A_on_valid' if f else
                    'only_A_off_valid' if r else 'both_donors_invalid')
    a,b = f['injection'],r['injection']
    if a=='unchanged' or b=='unchanged':
        require(a==b,REP)
        return dict(out,label='ADDR_NO_DIVERGENCE')
    if a==b=='absorbed':
        return dict(out,label='ADDR_BOTH_INJ_ABSORBED')
    if a!=b:
        return dict(out,label='ADDR_ONE_WAY_INJ_VALID')
    require(a==b=='effective',REP)
    s,sb = [[x['read'][k] for x in (f,r)] for k in METRICS]
    if s!=sb:
        label = 'BIDIR_METRIC_CONFLICT_UNRESOLVED'
    elif s==[False,True]:
        flip = all(w['changed_h'] and all(w['own'][k]!=w['cross'][k] for k in METRICS)
                   for w in (wf,wr))
        label = 'BIDIR_NON_ADDR_SUPPORTED_ON_PATH' if flip else 'BIDIR_UNRESOLVED'
    else:
        label = {(1,0):'BIDIR_ADDR_MEDIATED_ON_PATH',(0,0):'BIDIR_COUPLED_UNRESOLVED',
                 (1,1):'BIDIR_REDUNDANT_MIXED_UNRESOLVED'}[tuple(s)]
    return dict(out,label='ADDR_BIDIR_VALID',detail=label,table_S=s,table_SB=sb,
                states=[x['read']['state'] for x in (f,r)])

def substitution(n,mismatch,active,nf,read):
    reason = ('empty_finite_steps' if not n else mismatch if mismatch else
              'zero_disp_all' if not active else
              'absorbed_to_grid' if any(a and not b for a,b in active) else
              'absorbed_to_off_all' if not any(a for a,b in active) else None)
    detail = {'zero_disp_all':'zero_disp_before_nonfinite',
              'absorbed_to_off_all':'absorbed_before_nonfinite'}.get(reason) if nf else None
    out = dict(active=active,detail=detail)
    for k in METRICS:
        out[k] = ('eligible_but_unidentifiable: '+reason if reason else
                  'identifiable_no_recovery: nonfinite_after_valid' if nf else
                  'identifiable_recovered' if read[k] else 'identifiable_no_recovery: finite_fail')
    return out

def arm_stats(arms):
    result = {}
    for condition in ('qual','opp_broad','opp_full'):
        subset = [a for a in arms if a['qual'] and (condition=='qual' or any(
            row[condition] for row in a['rows']))]
        n = len(subset)
        k = sum(a['hits']>0 for a in subset)
        causes = Counter()
        masked = 0
        for a in subset:
            codes = set(row['bucket'].split('_')[0] for row in a['rows'])
            causes.update(codes)
            masked += bool(codes & {'C1a','C1b','C2b','C4','C6','C7'})
        result[condition] = dict(N=n,K=k,upper95=1-.05**(1/n) if n and not k else None,
                                 seed_counts=causes,N_undo_masked=masked)
    return result

def primary(pairs):
    require(len(pairs)==12,'ABORT_MISSING')
    ds = [b['hits']-a['hits'] for a,b in pairs]
    mags = [abs(x) for x in ds if x]
    total = sum(ds)
    p = sum(abs(sum(x*y for x,y in zip(signs,mags)))>=abs(total)
            for signs in itertools.product((-1,1),repeat=len(mags)))/2**len(mags)
    arms = [a for pair in pairs for a in pair]
    return dict(p_tot=p,T=total/256,d=[x/256 for x in ds],m=len(mags),
                Q_joint=[a['qual'] and b['qual'] for a,b in pairs],
                A2=arm_stats([a for a,b in pairs]),A3=arm_stats([b for a,b in pairs]),
                verdict='SIG_COMPOSITE_DIFF' if p<.05 else
                'NULL_NO_QUALIFIED' if not any(a['qual'] for a in arms) else
                'NULL_EVENTS_PRESENT' if any(a['hits'] for a in arms) else 'NULL_ZERO_EVENTS')

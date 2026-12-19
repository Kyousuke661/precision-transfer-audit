"""Only the pooled free-routing sign test is confirmatory."""
from collections import Counter
from itertools import product
from math import comb
from engine import N,E,P,B,M,I,Q,R,C,S,W,MATCH,STATES,CONDITIONS,OK,ZERO,DONOR
from inputs import require

U='U'
EVENTS={'rescue':['101'],'new':['001'],'gain':['101','001'],
        'dropped':['010'],'broken':['110'],'harm':['010','110']}

def score(pred,labels):
    require(len(pred['pred'])==len(labels))
    return [U if state>=DONOR else int(state in (OK,ZERO) and p==y and all(f) and all(u))
            for p,f,u,state,y in zip(pred['pred'],pred['finite'],pred['unique'],pred['state'],labels)]

def decision(d,table):
    pos=sum(v>0 for v in d)
    neg=sum(v<0 for v in d)
    m=pos+neg
    p=min(1.,2*sum(comb(m,i) for i in range(min(pos,neg)+1))/2**m)
    gain=table['101']+table['001']
    harm=table['110']+table['010']
    net=sum(d)
    require(net==gain-harm,'paired net')
    trade='not_applicable'
    if neg>pos and p<.05:
        label='REJECT_NEG_SEED_DIRECTION'
    elif table['110'] or (harm and (net<=0 or 4*table['010']>gain)) or neg>pos:
        label='REJECT_HARM_OR_TRADEOFF'
    elif pos>neg and p<.05 and net>0:
        label='POS_SEED_DIRECTION_WITH_NATIVE_RESCUE' if table['101'] else 'GENERAL_POS_DIRECTION_NO_NATIVE_RESCUE'
        if table['101']:
            trade='bounded_tradeoff' if table['010'] else 'lossless'
    elif m>=6:
        label='NO_DETECTED_DIRECTION_ADVANTAGE'
    else:
        label='INDECISIVE_INSUFFICIENT_SEEDS' if m else 'INDECISIVE_NO_DIFF'
    return dict(verdict='PRACTICAL_'+label,trade=trade,pos=pos,neg=neg,m=m,p=p,net=net,gain=gain,harm=harm)

def partition(rows):
    c=Counter(dict.fromkeys(('no_repro','no_repro_control_success','dir_and_ctrl','ortho','opposite',
                             'dir_only_det','unid_f','unid_ctrl'),0))
    for row in rows:
        f=row[S]
        controls=[row[k] for k in MATCH]
        if f==U:
            c['unid_f']+=1
        elif not f:
            c['no_repro']+=1
            c['no_repro_control_success']+=int(1 in controls)
        elif 1 in controls:
            c['dir_and_ctrl']+=1
            c['ortho']+=int(1 in controls[:3])
            c['opposite']+=int(controls[-1]==1)
        else:
            c['unid_ctrl' if U in controls else 'dir_only_det']+=1
    c['undetermined']=c['unid_f']+c['unid_ctrl']
    keys=['no_repro','dir_and_ctrl','dir_only_det']
    require(sum(c[k] for k in keys)+c['undetermined']==len(rows))
    return dict(counts=dict(c),bounds={k:[c[k],c[k]+c['unid_f' if k=='no_repro' else 'undetermined']] for k in keys})

def table(rows,cols,alphabet='01'):
    counts=Counter(''.join(str(r[k]) for k in cols) for r in rows)
    result={''.join(k):counts[''.join(k)] for k in product(alphabet,repeat=len(cols))}
    require(sum(result.values())==len(rows))
    return result

def interval(rows,left,right):
    def total(k,bound):
        return sum(bound if r[k]==U else r[k] for r in rows)
    return [total(left,0)-total(right,1),total(left,1)-total(right,0)]

def address(rows,harm=False):
    vals=[{k:1-r[k] if harm and r[k]!=U else r[k] for k in (S,C)} for r in rows]
    nine=table(vals,(S,C),'01U')
    return dict(cells=nine,route_range=[sum(r[C]==1 for r in vals),sum(r[C]!=0 for r in vals)])

def overlap(rows,left,right,event):
    out=Counter()
    for r in rows:
        def hit(k):
            prefix=str(r[N])+str(r[B])
            if r[k]==U and any(x.startswith(prefix) for x in EVENTS[event]):
                return U
            return int(prefix+str(r[k]) in EVENTS[event])
        out[str(hit(left))+str(hit(right))]+=1
    return {a+b:out[a+b] for a,b in product('01U',repeat=2)}

def flips(rows):
    static=[r[B]!=r[M] for r in rows]
    execution=[r[N]!=r[B] for r in rows]
    return dict(static=sum(static),execution=sum(execution),both=sum(a and b for a,b in zip(static,execution)),
                native_only=sum(r[N]>r[B] for r in rows),fp64_only=sum(r[N]<r[B] for r in rows),
                master_only=sum(r[M]>r[B] for r in rows),quantized_only=sum(r[M]<r[B] for r in rows))

def describe(rows):
    subsets={event:[r for r in rows if ''.join(str(r[k]) for k in (N,B,I)) in cells]
             for event,cells in EVENTS.items()}
    pairs=[(I,B),(Q,B),(R,B),(Q,I),(R,I),(S,W),(S,B),(C,B),(C,I)]+[(S,k) for k in MATCH]
    differences={a+'-'+b:interval(rows,a,b) for a,b in pairs}
    differences['sust_minus_three_ortho_sum']=[sum(differences[S+'-'+k][i] for k in MATCH[:3]) for i in range(2)]
    return dict(n=len(rows),success={c:sum(r[c]==1 for r in rows) for c in CONDITIONS[:-1]},
        unknown={c:sum(r[c]==U for r in rows) for c in CONDITIONS[:-1]},
        eight=table(rows,(N,B,I)),explicit=table(rows,(E,B,I)),native_exp_disagreement=sum(r[E]!=r[N] for r in rows),
        operators={c:table(rows,(N,B,c)) for c in (Q,R)},flips=flips(rows),
        rescue=partition(subsets['rescue']),paired=differences,
        overlap={a+'|'+b:{e:overlap(rows,a,b,e) for e in EVENTS} for a,b in ((I,Q),(I,R),(S,W),(I,C))},
        address={k:address(v,k in ('harm','broken','dropped')) for k,v in subsets.items()})

def summarize(groups):
    rows=[r for group in groups.values() for r in group]
    out=describe(rows)
    out['seed']={seed:describe(group) for seed,group in groups.items()}
    d={key:v['paired'][I+'-'+B][0] for key,v in out['seed'].items()}
    out['D']=d
    if len(d)==12:
        out['primary']=decision(list(d.values()),out['eight'])
    return out

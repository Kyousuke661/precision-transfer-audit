import hashlib
import json
import math
import os
import platform
import random
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
import torch
from torch.nn import functional as nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_default_dtype(torch.float64)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROJECT = HERE.parents[1].relative_to(ROOT)
SPEC = PROJECT / 'specs/T04_research.md'
SHA = '0f33e3ee09641645ba6a9ce2b1a44e996b3edaed9edb0cd4c27d7b8dbdf9df87'
SEEDS = dict(dev='t04_dev_20270401', confirm='t04_confirm_20270402')
ACTS = ('GELU', 'SiLU', 'SwiGLU')
NORMS = ('None', 'Pre-RMSNorm', 'Pre-LN')
ARCH = [act+'/'+norm for act in ACTS for norm in NORMS]
ROUTES = ('fixed_routing', 'free_running', 'oracle_routing')
ARMS = ('E_nat', 'E_rnd', 'C_nat', 'C_rnd')
POLICIES = ('cont_offgrid_strict', 'cont_offgrid_rep', 'opp_eqnorm', 'rand_eqnorm')
MODES = ('closed_loop', 'same_predecessor_replay')
BUCKETS = 'J5c J5b J5a J1 J1_unbounded J_amp J3 J2_deg J2_heal J4 J_other'.split()
EPS = 2**-17 + 2**-36


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_bytes(encode(obj))
    temp.replace(path)


def audit():
    require(platform.system() == 'Darwin' and Path.cwd() == ROOT, 'Mac root required')
    require(subprocess.check_output(['git','branch','--show-current']).strip() == b'feat/icml-T04', 'branch')
    require(sha(SPEC.read_bytes()) == sha(subprocess.check_output(['git','show','refs/icml/specs/T04:spec.md'])) == SHA, 'HUMAN_GATE spec')
    def upstream(task, name):
        return ROOT.parents[1]/('icml-'+task)/'project'/PROJECT/'runs'/task/name
    binding = upstream('T03','blind_binding.json').read_bytes()
    old = json.loads(binding)
    rule = upstream('T30','prospective.py').read_bytes()
    reg = upstream('T30','registration.json').read_bytes()
    require(sha(binding) == 'e2247c457f008ade63ac45fa62c803edb337703e8391831a601528b06b574d97' and
            old['source_commit'] == 'e61d923674b372940b4b38b59ad854567e539a97' and
            old['rule_sha256'] == sha(rule) == 'aec3413b117191e002fc2c426876bec1f9313cfd85b1aed01252ca13f3740b51' and
            old['registration_sha256'] == sha(reg) == '130a1b0dbc52f7e02c8d461ab8385898c6c1c11132d65986d7bd934b7b23dba4', 'HUMAN_GATE binding')
    generator = rule.split(b'def generate(seed):')[1].split(b'return rows')[0]
    require(all(part in generator for part in (b'len(perms) < 3', b'r.randrange(3)', b'A=3', b'auto_fp=sha(encode([S,perms,s0,inputs]))')), 'old identity')
    require(not set(SEEDS.values()).intersection([old['seed'],'d3000001','d3000002','d3000003']), 'seed')
    return dict(binding_sha256=sha(binding), source_commit=old['source_commit'], rule_sha256=sha(rule),
                registration_sha256=sha(reg), old_table_length=3, spec_sha256=sha(SPEC.read_bytes()))


def rng(*key):
    return random.Random(int(sha(encode(key)),16))


def sample(phase, group, index, stress=False):
    seed = SEEDS[phase]
    machine_id = f'{phase}_G{group}_{index}' if not stress else 'stress'
    stream = rng(seed, machine_id)
    size, length = (8,128) if stress else (stream.choice([4,6,8]),stream.choice([32,64,128]))
    gamma, rho = 4.0+2*group, stream.choice([1.5,2.0])
    initial = stream.randrange(size)
    moving = []
    while not moving:
        perms = []
        while len(perms) < 4:
            perm = stream.sample(range(size),size)
            if perm != list(range(size)) and perm not in perms:
                perms.append(perm)
        moving = [idx for idx, perm in enumerate(perms) if perm[initial] != initial]
    inputs = [stream.choice(moving)] + [stream.randrange(4) for _ in range(length-1)]
    return dict(machine_id=machine_id, seed=seed, group=f'G{group}', S=size, A=4, L=length,
                gamma=gamma,rho=rho,s0=initial,perms=perms,inputs=inputs,
                fp=sha(encode([size,4,length,gamma,rho,initial,perms,inputs])),
                auto_fp=sha(encode([size,perms,initial,inputs])))


def cohort(phase, previous=()):
    rows = [sample(phase,group,index) for group in range(1,5) for index in range(2 if phase=='dev' else 8)]
    combined = list(previous)+rows
    for field in ('fp','auto_fp'):
        require(len(set(row[field] for row in combined)) == len(combined), 'HUMAN_GATE collision')
    for row in combined:
        identity = list(range(row['S']))
        require(len(row['perms']) == len(set(map(tuple,row['perms']))) == row['A'] == 4 and
                all(sorted(perm)==identity and perm!=identity for perm in row['perms']) and
                row['perms'][row['inputs'][0]][row['s0']] != row['s0'], 'invalid machine')
    return rows


def quant(raw):
    return raw.bfloat16().double()


def constants(act):
    if act == 'GELU':
        base = nn.gelu(torch.tensor(-2.), approximate='none').item()
        deriv = .5*(1+math.erf(-2/math.sqrt(2)))-2*math.exp(-2)/math.sqrt(2*math.pi)
    else:
        base = nn.silu(torch.tensor(-2.)).item()
        sigmoid = 1/(1+math.exp(2))
        deriv = sigmoid*(1-2*(1-sigmoid))
    return -base, 1+base if act=='SwiGLU' else .5+deriv+base


PARAMS = {act:constants(act) for act in ACTS}


def update(value, arch, arm, rho, direction=0):
    if arm.startswith('I'):
        return (value,)
    act, norm = arch.split('/')
    size = len(value)
    rinv, normalized = 1., value
    if norm != 'None':
        centered = value if norm=='Pre-RMSNorm' else value-value.sum()/size
        rinv = 1./math.sqrt((centered*centered).sum().item()/size+EPS)
        if direction:
            rinv = math.nextafter(rinv, math.copysign(math.inf,direction))
        normalized = (1+2**-18)*(centered*rinv) if norm=='Pre-RMSNorm' else (
            math.sqrt(4.*(size-1)/(size*size)+EPS)*(centered*rinv)+(2.-size)/size)
    coeff, derivative = PARAMS[act]
    function = nn.gelu if act=='GELU' else nn.silu
    left, right = function(normalized-1.), function(-1.-normalized)
    psi = left*(normalized+1.)-right*(1.-normalized) if act=='SwiGLU' else (left-right)-coeff*normalized
    residual = ((rho-1. if arm.startswith('E') else -.5)/derivative)*psi
    return value+residual, rinv, normalized, residual


def perturb(raw, policy, key):
    grid = quant(raw)
    delta = grid-raw
    energy = float(delta.dot(delta))
    info = dict(energy=energy, active=energy>0, reason=None)
    if not math.isfinite(energy):
        info.update(energy=None,reason='nonfinite_energy')
        return raw, info
    if not energy:
        if delta.any():
            info['reason']='energy_underflow'
        return raw, info
    if policy.startswith('cont'):
        mid = raw+.5*delta
        split = torch.isfinite(mid) & (mid>torch.minimum(raw,grid)) & (mid<torch.maximum(raw,grid)) & (quant(mid)!=mid) & (mid!=raw)
        eta = float(delta[split].square().sum())/energy
        strict = policy.endswith('strict')
        actual = torch.where(delta!=0 if strict else split, mid, raw)
        info.update(eta=eta,unsplit=((delta!=0)&~split).nonzero().flatten().tolist())
        if strict and info['unsplit']:
            info['reason']='strict_unsplittable'
        elif not strict and (not split.any() or not (actual-raw).norm() or eta<.99):
            info['reason']='rep_empty' if not split.any() else 'rep_energy_or_underflow'
    else:
        if policy=='opp_eqnorm':
            actual = raw-delta
        else:
            stream = rng(*key)
            noise = torch.tensor([stream.gauss(0.,1.) for _ in raw])
            orth = noise-noise.dot(delta)/energy*delta
            if orth.norm()<=1e-12*noise.norm():
                info['reason']='orth_degenerate'
                return raw, info
            actual = raw+math.sqrt(energy)*(orth/orth.norm())
        displacement = actual-raw
        length = float(displacement.norm())
        if not length or not math.isfinite(length):
            info['reason']='displacement_underflow_or_nonfinite'
        else:
            cosine = float(displacement.dot(delta))/(length*math.sqrt(energy))
            error = abs(length/math.sqrt(energy)-1.)
            info.update(cosine=cosine, relative_error=error)
            if error>1e-6 or (cosine>-1+1e-6 if policy=='opp_eqnorm' else abs(cosine)>1e-6):
                info['reason']='norm_or_cosine_mismatch'
    info['actual_norm'] = float((actual-raw).norm())
    return actual, info


def address(history, route, gamma):
    if route==ROUTES[2]:
        weights = torch.zeros(len(history))
        weights[-1]=1.
        return weights
    size = history.shape[1]
    if route==ROUTES[0]:
        logits = torch.zeros(len(history))
        logits[-1]=gamma
    else:
        logits = gamma/(4*size)*(history[-1]*history).sum(dim=1)
        logits[-1]+=gamma*(1-1/size)
    exp = (logits-logits.max()).exp()
    return exp/exp.sum(dim=0)


def trajectory(row, arch, route, arm, direction=0, policy=None, replay=None, swap=None, donor=None):
    size, length = row['S'],row['L']
    codes = 2*torch.eye(size)-1
    inverse = torch.tensor(row['perms']).argsort(dim=1)
    truth = row['s0']
    history = torch.empty(length+1,size)
    history[0]=codes[truth]
    weights, raws, records = [], [], []
    targets = []
    mode = MODES[int(replay is not None)]
    for step, symbol in enumerate(row['inputs']):
        truth = row['perms'][symbol][truth]
        targets.append(truth)
        values = (swap['history'] if swap is not None else history)[:step+1]
        if replay is not None:
            weight, raw = replay['weights'][step], replay['raws'][step]
        else:
            weight = donor['weights'][step] if donor is not None else address(values,route,row['gamma'])
            raw = (weight[:,None]*values).sum(dim=0)
        weights.append(weight)
        raws.append(raw)
        agg = quant(raw) if arm.endswith('rnd') else raw
        if policy and torch.isfinite(raw).all():
            agg, info = perturb(raw,policy,(row['seed'],row['machine_id'],arch,route,mode,step))
            if info['active'] or info['reason']:
                info['step']=step+1
                records.append(info)
        history[step+1] = update(agg[inverse[symbol]],arch,arm,row['rho'],direction)[0]
    states = history[1:]
    finite = states.isfinite().all(dim=1)
    maximum = states.max(dim=1).values
    ties = (states==maximum[:,None]).sum(dim=1)>1
    symbol_ok = finite & ~ties & (states[torch.arange(length),targets]==maximum)
    errors = (states-codes[targets]).abs().amax(dim=1)
    bounded = symbol_ok & (errors<=.25)
    result = dict(steps=length,nonfinite_steps=int((~finite).sum()),ties=int(ties.sum()),
                  peak_error_finite=float(errors[finite].max()) if finite.any() else None,
                  peak_state_finite=float(states[finite].abs().max()) if finite.any() else None)
    for label, flags in [('S',symbol_ok),('B',bounded)]:
        result[label]=bool(flags.all())
        result['first_'+label+'_fail']=None if result[label] else int((~flags).nonzero()[0])+1
    if policy:
        active = sum(rec['active'] for rec in records)
        reasons = Counter(rec['reason'] for rec in records if rec['reason'])
        if not active:
            reasons['zero_active_steps']+=1
        result.update(active_steps=active,details=records,unidentifiable={'unidentifiable_'+name:count for name,count in reasons.items()},
                      identifiable=not reasons, symbol_only_unbounded=result['S'] and not result['B'])
    return result, dict(history=history,weights=weights,raws=raws,S=symbol_ok,B=bounded)


def classify(base, symbolic=False):
    flags = []
    for route in ROUTES[:2]:
        natural, rounded, correct, both = base[route]
        good = 'S' if symbolic else 'B'
        flags.append((natural['S'],natural[good],rounded['S'],rounded[good],correct[good],both[good]))
    fixed, free = flags
    cases = [any(not item[4] for item in flags),any(not item[5] for item in flags),
             any((item[0] and not item[2]) or (item[1] and not item[3]) for item in flags),
             all(not item[0] and item[3] for item in flags),all(not item[0] and item[2] for item in flags),
             all(item[0] and item[3] for item in flags) and not all(item[1] for item in flags),
             all(item[1] for item in flags),not fixed[0] and fixed[3] and not free[0] and not free[3],
             not fixed[0] and fixed[3] and free[1],all(not item[0] and not item[3] for item in flags),True]
    return BUCKETS[cases.index(True)]


def divergence(base):
    fixed, free = [base[route] for route in ROUTES[:2]]
    return {arm:dict(div_S_deg=first['S'] and not second['S'], div_B_deg=first['B'] and not second['B'],
                     div_S_heal=not first['S'] and second['S']) for arm,first,second in zip(ARMS,fixed,free)}


def triggers(div):
    return [arm for arm in ARMS[1:] if div[arm]['div_B_deg']]


def sensitivity(row,arch,route,arm,baseline,trace,direction):
    closed = trajectory(row,arch,route,arm,direction)[0]
    peaks = dict.fromkeys(['xnext','rinv','u','upd'],0.)
    inverse = torch.tensor(row['perms']).argsort(dim=1)
    skipped = 0
    for raw,symbol in zip(trace['raws'],row['inputs']):
        value = (quant(raw) if arm.endswith('rnd') else raw)[inverse[symbol]]
        reference = update(value,arch,arm,row['rho'])
        shifted = update(value,arch,arm,row['rho'],direction)
        differences = [abs(first-second) if isinstance(first,float) else float((first-second).abs().max())
                       for first,second in zip(reference,shifted)]
        if not all(map(math.isfinite,differences)):
            skipped+=1
            continue
        for name,difference in zip(peaks,differences):
            peaks[name]=max(peaks[name],difference)
    flips = [flag for flag in 'SB' if baseline[flag]!=closed[flag]]
    return dict(closed=closed,flips=flips,protect=bool(flips) and peaks['xnext']>0,nonfinite_pairs=skipped,
                **{'max_abs_delta_'+name:peak for name,peak in peaks.items()})


def swap_test(row,arch,arm,base,traces,stress):
    free = ROUTES[1]
    recipient = base[free][ARMS.index(arm)]
    result, trace = trajectory(row,arch,ROUTES[0],arm,swap=traces[free,arm])
    record = dict(same_value_history_replay=result)
    for flag in 'BS':
        when = recipient['first_'+flag+'_fail']
        record['fix_eliminates_first_'+flag+'_fail'] = bool(trace[flag][when-1]) if when else 'no_'+flag+'_failure'
    local = record['fix_eliminates_first_B_fail'] is True
    record['symbol_only_unbounded']=not local and record['fix_eliminates_first_S_fail'] is True
    if arm!='E_rnd':
        record['decision']='isolate_routing' if local else 'unresolved'
    else:
        available = base[free][3]['B']
        record['donor_available']=available
        recovered = False
        if available or stress:
            closed = trajectory(row,arch,free,arm,donor=traces[free,'C_rnd'])[0]
            recovered = closed['B']
            record.update(closed_loop_donor_swap=closed,donor_closed_loop_B_ok=recovered,
                          donor_symbol_only_unbounded=closed['S'] and not recovered)
        else:
            record['closed_loop_donor_swap']='donor_unavailable'
        record['decision']=['neither','local_only','donor_only','both'][int(local)+2*int(recovered)]
    return record


def paired_state(pair):
    if not all(item['identifiable'] for item in pair.values()):
        return 'eligible_but_unidentifiable'
    return 'identifiable_recovered' if all(item['B'] for item in pair.values()) else 'identifiable_no_recovery'


def evaluate(row,stress=False):
    identity = {route:{arm:trajectory(row,None,route,arm)[0] for arm in ('I_nat','I_rnd')} for route in ROUTES}
    units = sum(map(len,identity.values()))
    cells = {}
    for arch in ARCH:
        base, traces, rsqrt, swaps, counter, route_flags = {}, {}, {}, {}, {}, {}
        for route in ROUTES:
            base[route]=[]
            for arm in ARMS:
                outcome,trace = trajectory(row,arch,route,arm)
                units+=1
                base[route].append(outcome)
                traces[route,arm]=trace
                if route!=ROUTES[2] and not arch.endswith('/None') and arm!='C_rnd':
                    for direction in (-1,1):
                        rsqrt[f'{route}/{arm}/{direction}']=sensitivity(row,arch,route,arm,outcome,trace,direction)
                        units+=2
        bucket = classify(base)
        div = divergence(base)
        confound = not base[ROUTES[2]][0]['B']
        for route in ROUTES[:2]:
            natural, rounded, correct, both = base[route]
            sub = not natural['S'] and all(item['S'] for item in base[route][1:])
            bounded = all(item['B'] for item in base[route][1:])
            native, quantized = identity[route]['I_nat'],identity[route]['I_rnd']
            route_flags[route]=dict(Sub_S=sub,Sub_SB=sub and bounded,pseudo=sub and not bounded,
                AmpOnly=natural['S'] and not natural['B'] and bounded,
                identity_drift=not native['S'] and quantized['B'] and not confound,
                expansion_only=not natural['S'] and rounded['B'] and (native['B'] or (not native['S'] and not quantized['S'])))
        for arm in ARMS[1:] if stress else triggers(div):
            swaps[arm]=swap_test(row,arch,arm,base,traces,stress)
            units+=1+int(isinstance(swaps[arm].get('closed_loop_donor_swap'),dict))
        for policy in POLICIES:
            counter[policy]={}
            for mode in MODES:
                pair = {}
                if bucket=='J1' or stress:
                    for route in ROUTES[:2]:
                        replay = traces[route,'E_nat'] if mode==MODES[1] else None
                        pair[route]=trajectory(row,arch,route,'E_nat',policy=policy,replay=replay)[0]
                        units+=1
                counter[policy][mode]=dict(state=paired_state(pair) if pair else 'no_eligible',pair=pair)
        cells[arch]=dict(base=base,bucket=bucket,symbol_bucket=classify(base,True),J1_bounded=bucket=='J1',
            oracle_confound=confound,div=div,flags=route_flags,rsqrt=rsqrt,routing_swap=swaps,counter=counter,
            vectors={flag:[item[flag] for route in ROUTES[:2] for item in base[route]] for flag in 'SB'})
    require(units==438 if stress else 258<=units<=402,'unit count')
    return dict(identity=identity,cells=cells,units=units)


def environment():
    probe = torch.tensor([1+2**-8+2**-30,1+2**-8+2**-22])
    return dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                platform=platform.platform(),architecture=platform.machine(),threads=torch.get_num_threads(),
                device_summary=dict(cpu=True,mps=False,cuda=False),device_note='Mac CPU only by assignment; no GPU probes',
                bf16=dict(fp64=probe.tolist(),via_fp32=quant(probe.float()).tolist(),actual=quant(probe).tolist()))


def version():
    return dict(code_sha256=sha(Path(__file__).read_bytes()),config_sha256=sha(encode([SHA,SEEDS,environment(),sha((HERE/'test_t04.py').read_bytes())])))


def sealed(path, expected, compute=None):
    if path.exists():
        data = path.read_bytes()
        obj = json.loads(data)
        digest = obj.pop('digest')
        require(sha(encode(obj))==digest and data==encode(dict(obj,digest=digest)) and
                all(obj[key]==value for key,value in expected.items()),'HUMAN_GATE checkpoint mismatch')
        return obj
    require(compute is not None,'missing '+str(path))
    obj = dict(expected,**compute())
    save(path,dict(obj,digest=sha(encode(obj))))
    return obj


def batch(phase,rows,write=False,folder=HERE,calculate=evaluate):
    output = {}
    stamp = version()
    for row in rows:
        path = folder/'checkpoints'/phase/(row['machine_id']+'.json')
        output[row['machine_id']]=sealed(path,dict(row,**stamp),(lambda:calculate(row)) if write else None)
    return output


def stress_test():
    row = sample('dev',4,0,True)
    start = time.perf_counter()
    result = evaluate(row,True)
    digest = sha(encode(result))
    return dict(machine=row,units=result['units'],output_sha256=digest,wall_seconds=time.perf_counter()-start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def codepoints():
    output = {}
    for size in (4,6,8):
        for arch in ARCH:
            for rho in (1.5,2.):
                for arm in ('E_nat','C_nat'):
                    output[f'{size}/{arch}/{rho}/{arm}']=[float((update(code,arch,arm,rho)[0]-code).abs().max()) for code in 2*torch.eye(size)-1]
    return output


def timed(command):
    start = time.perf_counter()
    proc = subprocess.run(command.split(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    record = dict(cmd=command,wall_seconds=time.perf_counter()-start,exit_code=proc.returncode,output=proc.stdout)
    print(record,flush=True)
    return record


TEST = f'python3 -B -m pytest -q -p no:cacheprovider {HERE.relative_to(ROOT)}'


def gate(dev,write):
    def checks():
        test = timed(TEST+'/'+'test_t04.py')
        require(test['exit_code']==0,'tests')
        for machine in dev.values():
            for cell in machine['cells'].values():
                require(set(cell['routing_swap'])==set(triggers(cell['div'])),'swap coverage')
                require(cell['J1_bounded']==all(flags['Sub_SB'] for flags in cell['flags'].values()),'joint criterion')
                for policy in cell['counter'].values():
                    for test_mode in policy.values():
                        require(len(test_mode['pair'])==2*int(cell['J1_bounded']),'pair coverage')
        summarize(dev)
        return dict(test=test,codepoints=codepoints(),stress=stress_test(),
                    oracle_peak=max(cell['base'][ROUTES[2]][0]['peak_error_finite'] for machine in dev.values() for cell in machine['cells'].values()))
    record = sealed(HERE/'gate.json',dict(version(),dev_sha256=sha(encode(dev))),checks if write else None)
    stress = record['stress']
    require(record['test']['exit_code']==0 and stress['units']==438 and stress['wall_seconds']<=225 and
            stress['peak_rss_bytes']<=2**31 and torch.get_num_threads()==1,'stop before confirmation')
    print('gate',stress['units'],stress['wall_seconds'],stress['peak_rss_bytes'],flush=True)
    return record


def counts(items, keys=()):
    return {**dict.fromkeys(keys,0),**Counter(items)}


def summarize(data):
    machines = list(data.values())
    joint = [row for row in machines if all(cell['J1_bounded'] for cell in row['cells'].values())]
    clean = [row for row in joint if not any(cell['oracle_confound'] for cell in row['cells'].values())]
    table, transitions = {}, {}
    for arch in ARCH:
        cells = [row['cells'][arch] for row in machines]
        buckets = counts((cell['bucket'] for cell in cells),BUCKETS)
        require(sum(buckets.values())==len(data),'denominator')
        table[arch]=dict(buckets=buckets,symbol_buckets=counts((cell['symbol_bucket'] for cell in cells),BUCKETS),
            oracle_confound=sum(cell['oracle_confound'] for cell in cells),
            J1_clean=sum(cell['J1_bounded'] and not cell['oracle_confound'] for cell in cells),
            route_flags={route:counts(key for cell in cells for key,val in cell['flags'][route].items() if val) for route in ROUTES[:2]},
            rsqrt_flips=sum(bool(item['flips']) for cell in cells for item in cell['rsqrt'].values()),
            swaps=counts(arm+'/'+record['decision'] for cell in cells for arm,record in cell['routing_swap'].items()))
        source = arch.split('/')[0]+'/None'
        if source!=arch:
            pairs = [(row['cells'][source],row['cells'][arch]) for row in machines]
            transitions[arch]=dict(buckets={before:counts((right['bucket'] for left,right in pairs if left['bucket']==before),BUCKETS) for before in BUCKETS},
                divergence={arm+'/'+flag:counts((str(int(left['div'][arm][flag]))+str(int(right['div'][arm][flag])) for left,right in pairs),['00','01','10','11'])
                            for arm in ARMS for flag in ('div_B_deg','div_S_deg','div_S_heal')},
                joint_divergence=counts('->'.join(''.join(str(int(cell['div'][arm][flag])) for arm in ARMS for flag in ('div_B_deg','div_S_deg','div_S_heal')) for cell in pair) for pair in pairs))
    cells = [cell for row in machines for cell in row['cells'].values()]
    eligible = [cell for cell in cells if cell['J1_bounded']]
    sensitivity_records = [item for cell in cells for item in cell['rsqrt'].values()]
    counter = {}
    for policy in POLICIES:
        counter[policy]={}
        for mode in MODES:
            records = [cell['counter'][policy][mode] for cell in cells]
            pairs = [item['pair'] for item in records if item['state'].startswith('identifiable_')]
            counter[policy][mode]=dict(total=len(records),eligible=len(eligible),identifiable=len(pairs),
                states=counts((item['state'] for item in records),['no_eligible','eligible_but_unidentifiable','identifiable_no_recovery','identifiable_recovered']),
                symbol_only_pairs=sum(all(item['S'] for item in pair.values()) and not all(item['B'] for item in pair.values()) for pair in pairs),
                reasons_by_route=counts(route+'/'+reason for item in records for route,outcome in item['pair'].items() for reason in outcome['unidentifiable']))
    overview = dict(N=len(data),K=len(joint),K_oracle_clean=len(clean),K_by_group=counts((row['group'] for row in joint),['G1','G2','G3','G4']),
        units=sum(row['units'] for row in machines),J1_cells=len(eligible),cells=len(cells),
        J1_clean_cells=sum(not cell['oracle_confound'] for cell in eligible),
        J1_identity_bounded_both=sum(all(row['identity'][route]['I_nat']['B'] for route in ROUTES[:2]) for row in machines for cell in row['cells'].values() if cell['J1_bounded']),
        J1_drift_routes=sum(flags['identity_drift'] for cell in eligible for flags in cell['flags'].values()),
        J1_expansion_routes=sum(flags['expansion_only'] for cell in eligible for flags in cell['flags'].values()),
        oracle_confound=sum(cell['oracle_confound'] for cell in cells),buckets=counts((cell['bucket'] for cell in cells),BUCKETS),
        symbolic_J1=sum(cell['symbol_bucket']=='J1' for cell in cells),
        AmpOnly_routes=sum(flags['AmpOnly'] for cell in cells for flags in cell['flags'].values()),
        unbounded_successes=sum(item['S'] and not item['B'] for cell in cells for route in ROUTES[:2] for item in cell['base'][route]),
        base_nonfinite_steps=sum(item['nonfinite_steps'] for cell in cells for items in cell['base'].values() for item in items),
        rsqrt_pairs=len(sensitivity_records),writeback=sum(item['max_abs_delta_xnext']>0 for item in sensitivity_records),
        flips=sum(bool(item['flips']) for item in sensitivity_records),protect=sum(item['protect'] for item in sensitivity_records),
        swap_count=sum(len(cell['routing_swap']) for cell in cells),
        swap_decisions=counts(arm+'/'+record['decision'] for cell in cells for arm,record in cell['routing_swap'].items()),
        donor_unavailable=sum(record.get('donor_available') is False for cell in cells for record in cell['routing_swap'].values()),
        counter=counter)
    return dict(overview=overview,architectures=table,transitions=transitions,machines=data)


def main(stage):
    require(stage in ('dev','confirm','summarize'),'stage')
    upstream = audit()
    dev_rows = cohort('dev')
    dev = batch('dev',dev_rows,stage=='dev')
    checks = gate(dev,stage=='dev')
    if stage=='dev':
        return
    confirm = batch('confirm',cohort('confirm',dev_rows),stage=='confirm')
    if stage=='summarize':
        result = dict(dev=summarize(dev),confirm=summarize(confirm),upstream=upstream,gate=checks,
            environment=environment(),version=version(),arm_order=ARMS,route_order=ROUTES,parameters=PARAMS,
            semantics='S/B vectors fixed then free; base arrays in arm_order. First failures and active details one-based. Symbol bucket substitutes S for B. Replay is local only; no closed-loop claim. Divergence bits per arm: B_deg,S_deg,S_heal. Offgrid invalid paths retained but excluded from identifiable pairs.',
            unavailable=dict.fromkeys(['RoPE','archive_routing_failure','DFA_C1'],'unavailable_in_authorized_readonly_scope'),
            isolation=dict(unique_fp=len({row['fp'] for group in (dev,confirm) for row in group.values()}),
                           unique_auto_fp=len({row['auto_fp'] for group in (dev,confirm) for row in group.values()})))
        save(HERE/'results.json',result)
        print(result['confirm']['overview'])


if __name__=='__main__':
    main(sys.argv[1])

"""Standalone prospective CPU experiment. No repository imports."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import site
import sys
from collections import Counter

try:
    import torch
    SOURCE = "direct"
except ModuleNotFoundError:
    site.addsitedir(site.getusersitepackages())
    import torch
    SOURCE = "user_site_retry"

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
SCRIPT = Path(__file__).resolve()
REG = SCRIPT.with_name("registration.json")
DEV = ["d3000001", "d3000002", "d3000003"]
STRATA = dict(S1_low_gap=[4,6,8], S2_bf16_edge=[10,12],
              S3_mid_gap=[14,16,20], S4_high_gap=[24,30])
BITS = dict(bfloat16=8, float16=11, float32=24, float64=53)
MODES = ("fixed_routing", "free_running")
CONTROLS = ("rand_eqnorm", "opp_eqnorm", "cont_offgrid")
MAIN = dict(E0="float64", EB="bfloat16", C0="float64", CB="bfloat16")
F = torch.float64


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rng(*key):
    return random.Random(int(sha(encode(key)), 16))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def generate(seed):
    rows = []
    for group, gaps in STRATA.items():
        for i in range(10):
            r = rng("machine", seed, group, i)
            S, L = r.choice([4,6,8]), r.choice([32,48,64])
            gamma, rho = r.choice(gaps), r.choice([1.5,2.,2.5])
            s0 = r.randrange(S)
            moving = []
            while not moving:
                perms = []
                while len(perms) < 3:
                    perm = r.sample(range(S), S)
                    if perm != list(range(S)) and perm not in perms:
                        perms.append(perm)
                moving = [j for j,p in enumerate(perms) if p[s0] != s0]
            inputs = [r.choice(moving)] + [r.randrange(3) for _ in range(L-1)]
            rows.append(dict(S=S,A=3,L=L,gamma=gamma,rho=rho,s0=s0,perms=perms,
                             inputs=inputs,stratum=group,
                             fp=sha(encode([S,3,L,gamma,rho,s0,perms,inputs])),
                             auto_fp=sha(encode([S,perms,s0,inputs]))))
    rng("shuffle", seed).shuffle(rows)
    for i,m in enumerate(rows):
        m["id"] = f"m{i:02d}_{m['fp'][:12]}"
    return rows


def cohort(raw, dev):
    seed = raw.lower().removeprefix("0x")
    require(re.fullmatch("[0-9a-f]+", seed), "bad seed")
    known = [m for s in DEV for m in generate(s)]
    require(seed in DEV if dev else int(seed,16) not in map(lambda s:int(s,16), DEV),
            "seed mode mismatch")
    batch = generate(seed)
    require(len(batch) == 40, "cohort size")
    for field in ("fp", "auto_fp"):
        prior = {m[field] for m in known}
        current = {m[field] for m in batch}
        require(len(prior) == 120 and len(current) == 40 and
                (dev or prior.isdisjoint(current)), "collision " + field)
    return seed, batch


def predict(m):
    S,L,g,r = (m[k] for k in ("S","L","gamma","rho"))
    peaks, b2, b3 = {}, {}, {}
    q = (L-1)*math.exp(-g)
    for d,p in BITS.items():
        e = peak = 0.
        for n in range(1,L):
            tail = (S-1)/S*n*math.exp(-g)
            u = e + 2*tail/(1+n/S*math.exp(2-g)+tail)
            v = 0. if u <= 2**(-p-1) else max(u,2**(-p))
            peak = max(peak,v)
            e = r*v
        peaks[d] = peak
        b2[d] = g > p*math.log(2)
        b3[d] = 2*q/(1+q) <= 2**(-p-1)
    labels = {d:v < 1/r for d,v in peaks.items()}
    return dict(machine=m,peak=peaks,strict_threshold=1/r,ours=labels,
                baselines=dict(B1_monotone_precision=dict.fromkeys(BITS,labels["float64"]),
                               B2_single_distractor_tau=b2,B3_snap_only_no_rho=b3))


def rt(a,d="bfloat16"):
    return a.to(getattr(torch,d)).to(F)


def finite(x):
    return bool(torch.isfinite(x).all())


def number(x):
    return x if math.isfinite(x) else str(x)


def vector(a):
    return list(map(number,a.tolist()))


def norm(a):
    return math.hypot(*a.tolist())


def cosine(a,b):
    return float((a/norm(a)) @ (b/norm(b)))


def audit(a,b,c,strategy):
    delta, actual = b-a,c-a
    r,n = norm(delta),norm(actual)
    ratio = n/r
    err = abs(n-r)/r
    cos = cosine(actual,delta) if n and math.isfinite(n) else None
    active = delta != 0
    between = ((c > torch.minimum(a,b)) & (c < torch.maximum(a,b)))[active]
    off = (rt(c) != c)[active]
    log = dict(candidate=vector(c),actual=vector(actual),cosine=cos,
               amplitude_ratio=number(ratio),relative_norm_error=number(err),
               strictly_between=between.tolist(),offgrid=off.tolist())
    if cos is None or not finite(c):
        reason = {"rand_eqnorm":"norm_tol","opp_eqnorm":"opp_tol",
                  "cont_offgrid":"cont_dir_tol"}[strategy]
    elif strategy == "rand_eqnorm":
        if err > .01:
            reason = "norm_tol"
        elif torch.equal(actual,delta) or cos > .26:
            reason = "same_dir_degenerate"
        elif cos < -.26:
            reason = "opp_dir_degenerate"
        else:
            reason = None
    elif strategy == "opp_eqnorm":
        reason = "opp_tol" if err > .01 or cos > -.99 else None
    elif cos < .99:
        reason = "cont_dir_tol"
    elif not bool(between.all()):
        reason = "not_strictly_between"
    elif not bool(off.all()):
        reason = "not_offgrid"
    else:
        reason = None
    return reason,log


def intervene(a,d,key):
    b = rt(a) if d in CONTROLS else rt(a,d)
    if d not in CONTROLS:
        status = ("nonfinite_shift" if not finite(a) or not finite(b) else
                  "zero_shift" if torch.equal(a,b) else "effective")
        return b,dict(shift_class=status)
    delta = b-a
    log = dict(a=vector(a),delta=vector(delta),r=number(norm(delta)))
    def reject(reason):
        return a,dict(log,shift_class="unmatchable_"+reason)
    if not finite(a) or not finite(b):
        return reject("nonfinite")
    if torch.equal(a,b):
        return a,dict(log,shift_class="zero_shift")
    if d == "rand_eqnorm":
        active = (delta != 0).nonzero().flatten().tolist()
        if len(active) < 2:
            return reject("1d")
        stream = rng(*key)
        for draw in range(1,129):
            u = torch.zeros_like(a)
            u[active] = torch.tensor([stream.gauss(0,1) for _ in active],dtype=F)
            if norm(u) and abs(cosine(u,delta)) <= .25:
                log["draw"] = draw
                c = a + norm(delta)*(u/norm(u))
                break
        else:
            return reject("dir_draw_exhausted")
    else:
        c = a-delta if d == "opp_eqnorm" else a+.75*delta
    reason,details = audit(a,b,c,d)
    log.update(details)
    return reject(reason) if reason else (c,dict(log,shift_class="effective"))


def update(u,kind,rho):
    if kind == "C":
        m = 2*u
        p,q = m+1,m-1
        return torch.relu(p)-torch.relu(q)-1,dict(phi_mul=m,phi_pre1=p,phi_pre2=q)
    m,n = rho*u,(-rho)*u
    p,q = m-(rho-1),n-(rho-1)
    return torch.relu(p)-torch.relu(q),dict(phi_mul1=m,phi_mul2=n,phi_pre1=p,phi_pre2=q)


def failure(stages,target):
    for name,x in stages.items():
        if not finite(x):
            return "nonfinite:"+name
    h = stages["h_t"]
    if int((h == h.max()).sum()) != 1:
        return "tie"
    if int(h.argmax()) != target:
        return "wrong_state"


def truth(m):
    states = [m["s0"]]
    inv = []
    for x in m["inputs"]:
        p = m["perms"][x]
        states.append(p[states[-1]])
        inv.append(torch.tensor([p.index(i) for i in range(m["S"])]))
    return states,inv,2*torch.eye(m["S"],dtype=F)[states]-1


def arm(m,mode,kind,d,context):
    states,inv,ideal = context
    H = torch.empty_like(ideal)
    H[0] = ideal[0]
    logs,replay = [],[]
    first = None
    broken = False
    for t in range(1,m["L"]+1):
        U = ideal[:t] if mode == MODES[0] else H[:t]
        dot = torch.mv(U,U[-1])
        bias = torch.full((t,),2-m["gamma"],dtype=F)
        bias[-1] = 0
        z = .5*dot+bias
        alpha = torch.softmax(z,dim=0)
        a = torch.mv(H[:t].T,alpha)
        def step(strategy):
            u,log = intervene(a,strategy,(m["id"],mode,strategy,t))
            y,mid = update(u,kind,m["rho"])
            h = y[inv[t-1]]
            reason = failure(dict(dot_t=dot,z_t=z,alpha_t=alpha,a_t=a,a_eff=u,
                                  **mid,y_t=y,h_t=h),states[t])
            return h,dict(log,step=t,ok=reason is None,reason=reason)
        H[t],row = step(d)
        logs.append(row)
        if not row["ok"] and first is None:
            first = dict(step=t,reason=row["reason"])
        if kind == "E" and d == "bfloat16":
            broken |= (row["reason"] or "").startswith("nonfinite:")
            if broken:
                replay.append(dict(step=t,status="ref_nonfinite_unmatchable"))
            else:
                paired = {s:step(s)[1] for s in ("float64",)+CONTROLS}
                paired["none"] = paired.pop("float64")
                paired["bf16"] = row
                replay.append(dict(step=t,a=vector(a),bf16=vector(rt(a)),
                                   delta=vector(rt(a)-a),arms=paired))
    counts = Counter(row["shift_class"] for row in logs)
    effective,zero = counts["effective"],counts["zero_shift"]
    unmatched = sum(v for k,v in counts.items() if k.startswith("unmatchable_"))
    result = dict(success=first is None,first_fail=first,logs=logs,effective_steps=effective,
                  zero_shift_steps=zero,nonfinite_steps=counts["nonfinite_shift"],
                  unmatchable_steps=unmatched,all_zero_shift=zero==len(logs))
    if d in CONTROLS:
        result["identifiable"] = effective > 0 and unmatched == 0
    if replay:
        result["same_predecessor_replay"] = replay
    return result


def bucket(a,b):
    if a != b:
        return "J2"
    if a[2] == "0":
        return "J5c"
    if a[3] == "0":
        return "J5b"
    return {"0111":"J1","1111":"J3","0011":"J4","1011":"J5a"}[a]


SCOPES = {"cross_mode_j1":MODES, **{mode:(mode,) for mode in MODES}}


def classify(modes):
    codes = {mode:"".join(str(int(row["main"][k]["success"])) for k in MAIN)
             for mode,row in modes.items()}
    a,b = [codes[k] for k in MODES]
    group = bucket(a,b)
    tests = {}
    for scope,selected in SCOPES.items():
        eligible = group == "J1" if len(selected)==2 else codes[scope][:2]=="01"
        tests[scope] = {}
        for strategy in CONTROLS:
            rolls = {k:modes[k]["closed_loop_rollout"][strategy] for k in selected}
            missing = {k:("all_zero_shift" if r["all_zero_shift"] else "unmatchable")
                       for k,r in rolls.items() if not r["identifiable"]}
            tests[scope][strategy] = dict(eligible=eligible,is_j1=group=="J1",
                unavailable=missing,identifiable=eligible and not missing,
                qualified_recovery=eligible and not missing and all(r["success"] for r in rolls.values()))
    return dict(v_fix=a,v_free=b,bucket=group,tests=tests)


def summarize(rows):
    codes = [format(i,"04b") for i in range(16)]
    joint = {k:dict.fromkeys(codes,0) for k in codes}
    groups = dict.fromkeys(["J1","J2","J3","J4","J5a","J5b","J5c"],0)
    cases = {i:classify(row["modes"]) for i,row in rows.items()}
    for case in cases.values():
        joint[case["v_fix"]][case["v_free"]] += 1
        groups[case["bucket"]] += 1
    tests = {}
    for scope in SCOPES:
        tests[scope] = {}
        for s in CONTROLS:
            pairs = {i:c["tests"][scope][s] for i,c in cases.items()}
            eligible = [i for i,r in pairs.items() if r["eligible"]]
            valid = [i for i in eligible if pairs[i]["identifiable"]]
            recovered = [i for i in valid if pairs[i]["qualified_recovery"]]
            breakdown = Counter("+".join(k for k in MODES if k in pairs[i]["unavailable"])
                                for i in eligible if i not in valid)
            status = ("no_eligible" if not eligible else
                      "eligible_but_unidentifiable" if not valid else
                      "identifiable_no_recovery" if not recovered else "identifiable_recovered")
            tests[scope][s] = dict(eligible_count=len(eligible),identifiable_count=len(valid),
                qualified_recovery_count=len(recovered),unidentifiable_breakdown=dict(breakdown),
                eligible_ids=eligible,identifiable_ids=valid,recovered_ids=recovered,test_status=status)
    return dict(sample_size=len(rows),joint=joint,buckets=groups,N_J1=groups["J1"],
                joint_support=groups["J1"]>0,tests=tests,
                fixed_routing={a:sum(joint[a].values()) for a in codes},
                free_running={b:sum(joint[a][b] for a in codes) for b in codes})


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def checkpoint(path,binding,compute):
    if path.exists():
        data = path.read_bytes()
        saved = json.loads(data)
        payload = saved["payload"]
        require(data == encode(dict(binding=binding,payload=payload,
                                    payload_sha256=sha(encode(payload)))),f"checkpoint mismatch {path}")
    else:
        payload = compute()
        atomic(path,encode(dict(binding=binding,payload=payload,payload_sha256=sha(encode(payload)))))
    return payload


def prediction_files(meta,rows):
    return {"predict_details.json":dict(meta=meta,cases=rows),
            "baselines_predictions.json":{i:r["baselines"] for i,r in rows.items()},
            "predictions.json":{i:r["ours"] for i,r in rows.items()}}


def verify_files(folder,files):
    hashes = {}
    for name,obj in files.items():
        data = (folder/name).read_bytes()
        require(data == encode(obj),"seal mismatch "+name)
        hashes[name] = sha(data)
    return hashes


def publish(folder,files):
    marker = folder/list(files)[-1]
    if marker.exists():
        verify_files(folder,files)
        return
    for name,obj in files.items():
        path = folder/name
        data = encode(obj)
        if path.exists():
            require(path.read_bytes()==data,"partial output mismatch "+name)
        else:
            atomic(path,data)


def score_machine(m,folder,bind):
    ctx = truth(m)
    modes = {}
    digests = {}
    for mode in MODES:
        arms = {}
        for name,d in {**MAIN,"float16":"float16","float32":"float32",
                       **{s:s for s in CONTROLS}}.items():
            kind = "C" if name.startswith("C") else "E"
            path = folder/"arms"/m["id"]/mode/(name+".json")
            arms[name] = checkpoint(path,dict(bind,mode=mode,arm=name,kind=kind,intervention=d),
                                    lambda:arm(m,mode,kind,d,ctx))
            digests[mode+"/"+name] = sha(path.read_bytes())
        replay = arms["EB"].pop("same_predecessor_replay")
        precision = {}
        for d,key in zip(BITS,("EB","float16","float32","E0")):
            precision[d] = {k:v for k,v in arms[key].items() if k!="logs" or key==d}
            if key != d:
                precision[d]["logs_from_main"] = key
        modes[mode] = dict(main={k:arms[k] for k in MAIN},precision=precision,
                           same_predecessor_replay=replay,
                           closed_loop_rollout={k:arms[k] for k in CONTROLS})
    result = dict(machine=m,states=ctx[0],modes=modes,**classify(modes))
    manifest = dict(arm_sha256=digests,result_sha256=sha(encode(result)))
    saved = checkpoint(folder/(m["id"]+".json"),bind,lambda:manifest)
    require(saved==manifest,"score manifest mismatch")
    return result


def run(stage,raw,out,dev=False,predictions=None):
    cfg = json.loads(REG.read_bytes())
    require(cfg["development_seeds"]==DEV and cfg["strata"]==STRATA and
            cfg["sample_size"]==40,"registration mismatch")
    seed,batch = cohort(raw,dev)
    meta = dict(stage="predict",seed=seed,dev_mode=dev,script_sha256=sha(SCRIPT.read_bytes()),
                config_sha256=sha(REG.read_bytes()),python=sys.version,torch=str(torch.__version__))
    folder = out/"checkpoints"/stage
    def binding(m):
        return dict(meta,id=m["id"],fp=m["fp"],auto_fp=m["auto_fp"])
    if stage == "predict":
        rows = {}
        for m in batch:
            expected = predict(m)
            row = checkpoint(folder/(m["id"]+".json"),binding(m),lambda:expected)
            require(row==expected,"prediction checkpoint mismatch")
            rows[m["id"]] = row
        publish(out,prediction_files(meta,rows))
        return
    require(stage=="score" and predictions and predictions.name=="predictions.json","predictions required")
    expected = prediction_files(meta,{m["id"]:predict(m) for m in batch})
    hashes = verify_files(predictions.parent,expected)
    meta = dict(meta,stage="score",prediction_sha256=hashes)
    rows = {m["id"]:score_machine(m,folder,binding(m)) for m in batch}
    labels = {i:{d:r["modes"]["free_running"]["precision"][d]["success"] for d in BITS}
              for i,r in rows.items()}
    verify_files(predictions.parent,expected)
    publish(out,{"observed_details.json":dict(meta=meta,cases=rows),
                 "score_summary.json":summarize(rows),"observed.json":labels})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("predict","score"))
    parser.add_argument("--seed",required=True)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--allow-dev-seed",action="store_true")
    args = parser.parse_args()
    run(args.stage,args.seed,args.out,args.allow_dev_seed,args.predictions)
    loaded = sorted({str(Path(mod.__file__).resolve()) for mod in list(sys.modules.values())
                     if getattr(mod,"__file__",None) and not mod.__file__.startswith("<")})
    print(json.dumps(dict(torch_file=torch.__file__,source=SOURCE,isolated=sys.flags.isolated,
                          threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
                          module_paths=loaded)))


if __name__ == "__main__":
    main()

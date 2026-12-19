"""CPU-only audit of sealed synthetic trajectories. Never import the predictor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path("experiments_upgrade/icml2027_rounding")
SPEC = "17b14406310b31989588ae75316ef513c78920c5737c4f2e7765da5ec1567a4a"
SOURCE = "e61d923674b372940b4b38b59ad854567e539a97"
RULE = "aec3413b117191e002fc2c426876bec1f9313cfd85b1aed01252ca13f3740b51"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def atomic(path, data):
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(data)
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)

import math
import resource
from collections import Counter
from itertools import product

BASE = Path.cwd()/ROOT/"protocol"
SRC = BASE/"inputs/full/prospective"
ADJ = "cab08108ed7ac9f036a4ec48811b8a475af4879c"
INDEX = "4a6e8ceefaff738ca728720d43c4d7371ee4a7c880d68e8f1732abf2fee7472e"
DEV = ["d3000001","d3000002","d3000003"]
BITS = dict(bfloat16=8,float16=11,float32=24,float64=53)
MODES = ("fixed_routing","free_running")
STRAT = ("cont_offgrid","rand_eqnorm","opp_eqnorm")
MAIN = ("E0","EB","C0","CB")
CROSS = "cross_mode_j1"
NA = "not_recorded_in_sealed_artifact"
DEVICE = dict(cpu=True,mps=False,cuda=False)
NOTE = "Mac CPU only. GPU excluded, availability unprobed. Inherits T30 arm64 bfloat16 double rounding and FP64 cancellation/overflow risks. No CUDA, real arithmetic, training or unlimited-length inference."


def pack(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def save(path,x):
    atomic(path,pack(x)+b"\n")


def scalar(m):
    g,r,n = m["gamma"],m["rho"],m["S"]
    leaks = [2*t/(1+i/n*math.exp(2-g)+t) for i in range(1,m["L"])
             for t in [(n-1)/n*i*math.exp(-g)]]
    q = len(leaks)*math.exp(-g)
    peaks,labels,b2,b3 = {},{},{},{}
    for d,p in BITS.items():
        half = 2**(-p-1)
        prev = peak = 0.
        for leak in leaks:
            u = prev + leak
            residual = max(u,half*2) if u>half else 0.
            prev = residual*r
            peak = max(peak,residual)
        peaks[d],labels[d] = peak,peak<1/r
        b2[d],b3[d] = g>p*math.log(2),2*q/(1+q)<=half
    return dict(machine=m,peak=peaks,ours=labels,strict_threshold=1/r,
                baselines=dict(B1_monotone_precision=dict.fromkeys(BITS,labels["float64"]),
                               B2_single_distractor_tau=b2,B3_snap_only_no_rho=b3))


def batch(doc,seed,dev,reg,b):
    meta = doc["meta"]
    require(meta["stage"]=="predict" and meta["seed"]==seed and meta["dev_mode"] is dev
            and meta["script_sha256"]==RULE and meta["config_sha256"]==b["registration_sha256"],"prediction metadata")
    rows = {}
    counts = Counter()
    for i,(name,row) in enumerate(sorted(doc["cases"].items())):
        m = row["machine"]
        fp = {k:sha(pack([m[x] for x in fields.split()])) for k,fields in
              [("fp","S A L gamma rho s0 perms inputs"),("auto_fp","S perms s0 inputs")]}
        require(all(m[k]==v for k,v in fp.items()) and name==m["id"]==f"m{i:02}_{m['fp'][:12]}","fingerprint")
        counts[m["stratum"]] += 1
        require(m["gamma"] in reg["strata"][m["stratum"]] and pack(row)==pack(scalar(m)),"scalar or strata")
        rows[name] = fp
    require(len(rows)==reg["sample_size"] and counts==dict.fromkeys(reg["strata"],10),"incomplete batch")
    return rows


def isolation(prior,held,index):
    require(index and prior==index["development"] and held==index["held_out"],"missing or inconsistent authorized index")
    checks = {}
    for key in ("fp","auto_fp"):
        a = [v[key] for group in prior.values() for v in group.values()]
        b = [v[key] for v in held.values()]
        require(a and b and len(set(a+b))==len(a+b),"duplicate or leaked "+key)
        checks[key] = dict(development=len(a),held_out=len(b),overlap=len(set(a)&set(b)))
    require(checks==index["checks"],"index counts")
    return checks


def seed_check(seeds,seed):
    require(seeds==DEV and int(seed,16) not in {int(x,16) for x in seeds},"seed collision")


def parent(child,expected):
    data = git("cat-file","commit",child)
    require([s for s in data.split(b"\n\n")[0].splitlines() if s.startswith(b"parent ")]
            ==[b"parent "+expected.encode()],"invalid sealing order")
    return sha(data)


def preflight(src,out,audit):
    raw = (src/"binding.json").read_bytes()
    copy = out/"blind_binding.json"
    if not copy.exists():
        atomic(copy,raw)
    require(copy.read_bytes()==raw,"binding mismatch")
    hashes = audit["input_sha256"] = {"binding.json":sha(raw)}
    def blob(commit,name,expected=None,local=None):
        content = git("cat-file","blob",commit+":"+name)
        require(expected is None or sha(content)==expected,"hash mismatch "+name)
        if local:
            require(local.is_file() and not local.is_symlink() and content==local.read_bytes(),"copy mismatch "+name)
        hashes[commit+":"+name] = sha(content)
        return content
    spec = blob("refs/icml/specs/T03","spec.md",SPEC)
    require(spec==(ROOT/"specs/T03_research.md").read_bytes(),"local spec")
    require(git("rev-parse","refs/icml/adjudication/T03/provenance").decode().strip()==ADJ,"authority")
    folder = BASE/"inputs/T03/adjudication"
    decision = json.loads(blob(ADJ,"decision.json",local=folder/"decision.json"))
    require(decision["binding_sha256"]==sha(raw) and decision["manifest_sha256"]==INDEX
            and decision["decision"]=="REVERIFY" and decision["spec_sha256"]==SPEC,"decision mismatch")
    index = json.loads(blob(ADJ,"manifest.json",INDEX,folder/"manifest.json"))
    blob(ADJ,"ruling.md",local=BASE/"T03_EVIDENCE.md")
    blob(ADJ,"derive.py",local=BASE/"sealed_provenance.py")
    b = json.loads(raw)
    require(index["binding_sha256"]==sha(raw) and index["source_commit"]==SOURCE==b["source_commit"]
            and b["rule_sha256"]==RULE,"source")
    stages = index["stages"]
    chain = [SOURCE]
    for k in ("rule","draw","predict","score"):
        oid = git("rev-parse","refs/icml/blind/"+k).decode().strip()
        require(oid==stages[k] and (k=="draw" or oid==b[("prediction" if k=="predict" else k)+"_commit"]),"stage")
        chain.append(oid)
    chain.append(ADJ)
    for a,c in zip(chain,chain[1:]):
        hashes["commit:"+c] = parent(c,a)
    audit["commit_chain"] = chain
    rule = blob(stages["rule"],"prospective.py",RULE)
    cfg = blob(stages["rule"],"registration.json",b["registration_sha256"])
    reg = json.loads(cfg)
    draw = json.loads(blob(stages["draw"],"draw.json",local=src/"draw.json"))
    require(draw=={k:b[k] for k in ("rule_commit","seed","rule_sha256","registration_sha256","source_commit")},"draw")
    name = str(ROOT/"handbacks/T30_handback.json")
    upstream = index["source_sha256"]
    receipt = json.loads(blob(SOURCE,name,upstream[name]))
    refs = {a["path"]:a["sha256"] for a in receipt["artifacts"]}
    require(receipt["task_id"]=="T30" and receipt["status"]=="completed" and len(refs)==len(receipt["artifacts"]),"receipt")
    def source(file):
        key = str(ROOT/"runs/T30"/file)
        require(upstream[key]==refs[key],"source digest")
        return blob(SOURCE,key,refs[key])
    require(source("prospective.py")==rule and source("registration.json")==cfg,"rule mismatch")
    test,log = source("test_prospective.py"),source("pytest.log")
    require(b'publish(out,prediction_files(meta,rows))\n        return' in rule
            and rule.index(b'if stage == "predict":')<rule.index(b'rows = {m["id"]:score_machine')
            and all(x in test for x in [b'test_registration_and_static',b'pytest.fail("forward in prediction")',
                b'monkeypatch.setattr(p,key,forbidden)',b'p.run("predict",p.DEV[0],tmp_path,True)'])
            and b" passed in " in log and b"failed" not in log,"prediction isolation")
    seed_check(reg["development_seeds"],b["seed"])
    prior = {s:batch(json.loads(source("dev_runs/"+s+"/predict_details.json")),s,True,reg,b) for s in DEV}
    pred = ("predict_details.json","predictions.json","baselines_predictions.json")
    score = ("observed_details.json","observed.json","score_summary.json")
    manifests = b["file_sha256"]
    require(set(manifests)==set(pred+score) and all(b[k+"_sha256"]==manifests[k+".json"] for k in ("predictions","observed")),"manifest")
    def read(stage,name):
        return json.loads(blob(stages[stage],name,manifests[name],src/stage/name))
    details = read("predict",pred[0])
    held = batch(details,b["seed"],False,reg,b)
    for file,key in zip(pred[1:],("ours","baselines")):
        require(pack(read("predict",file))==pack({i:r[key] for i,r in details["cases"].items()}),"predictions")
    audit.update(checks=isolation(prior,held,index),seed_overlap=False,development_seeds=DEV,seed=b["seed"],
                 fingerprints=dict(development=prior,held_out=held),copy_sha256=sha(copy.read_bytes()))
    pa = index["prediction_audit"]
    require(pa["matched_machines"]==len(held) and pa["matched_labels"]==len(held)*len(BITS)
            and pa["baselines_match"] is True and pa["historical_runtime_forward_counter"]==NA
            and pa["static_rule_sha256"]==RULE,"prediction audit")
    audit["zero_forward_evidence"] = dict(pa,static_path="prospective.py run predict publishes and returns before score_machine",
        guard="test_prospective.py test_registration_and_static + pytest.log",strata=dict(Counter(r["machine"]["stratum"] for r in details["cases"].values())))
    obs,labels,summary = [read("score",x) for x in score]
    require(obs["meta"]==dict(details["meta"],stage="score",prediction_sha256={k:manifests[k] for k in pred})
            and set(obs["cases"])==set(labels)==set(held),"score binding")
    return details,obs,labels,summary,spec.decode()


def cite(path,**fields):
    return dict(cited_from_sealed_observation=True,source=path,**fields)


def trajectory(logs,path):
    coords = [(abs(v),i,j,v) for i,row in enumerate(logs) for j,v in enumerate(row.get("a",[]))
              if type(v) in (float,int)]
    peak = NA
    if coords:
        mag,i,j,v = max(coords)
        loc = path.replace("[*]",f"[{logs[i]['step']-1}]") if "[*]" in path else f"{path}[{i}]"
        peak = cite(f"{loc}.a[{j}]",value=v,abs_value=mag)
    return cite(path,length=len(logs),step_ok=[r.get("ok",NA) for r in logs] if logs and "ok" in logs[0] else NA,
                failure_reasons={str(r["step"]):r["reason"] for r in logs if r.get("reason")},
                unmatched_steps={str(r["step"]):r["shift_class"] for r in logs if r.get("shift_class","").startswith("unmatchable_")},max_abs_finite_a=peak,state_extrema=NA,
                ties=[r["step"] for r in logs if r.get("reason")=="tie"],
                nonfinite=[r["step"] for r in logs if (r.get("reason") or "").startswith("nonfinite:")],
                shift_classes=dict(Counter(r["shift_class"] for r in logs if "shift_class" in r)),
                step_fields="ok, reason, step, shift_class; full vectors and matching evidence at source where recorded")


def roll(arm,n,path,strategy=False):
    logs = arm["logs"]
    require(len(logs)==n and all(r["step"]==i and type(r["ok"]) is bool and r["ok"]==(r["reason"] is None)
                                 for i,r in enumerate(logs,1)),"step pairing "+path)
    bad = next((dict(step=r["step"],reason=r["reason"]) for r in logs if not r["ok"]),None)
    counts = Counter(r["shift_class"] for r in logs)
    unmatched = sum(v for k,v in counts.items() if k.startswith("unmatchable_"))
    result = dict(success=bad is None,first_fail=bad,effective_steps=counts["effective"],
                  nonfinite_steps=counts["nonfinite_shift"],zero_shift_steps=counts["zero_shift"],
                  all_zero_shift=counts["zero_shift"]==n,unmatchable_steps=unmatched)
    if strategy:
        result["identifiable"] = bool(counts["effective"] and not unmatched)
    require(pack(result)==pack({k:arm[k] for k in result}),"rollout mismatch "+path)
    return result,cite(path,first_fail=arm["first_fail"],steps=trajectory(logs,path+".logs"))


def direction(logs,s,path):
    active = [r for r in logs if r["shift_class"]=="effective"]
    cos = [r.get("cosine") for r in active]
    known = bool(active) and all(type(v) in (float,int) for v in cos)
    deviation = known and all(v<1 for v in cos) and all(
        r.get("actual") and r.get("delta") and r["actual"]!=r["delta"] for r in active)
    return cite(path,actual_observations=[{k:r.get(k,NA) for k in ("step","cosine","amplitude_ratio","relative_norm_error")} for r in active],
                effective_steps=[r["step"] for r in active],
                cosine_range=[min(cos),max(cos)] if known else NA,
                actual_direction=("deviates_from_rounding" if deviation else "direction_mechanism_unidentified")
                if s!="cont_offgrid" else "continuous" if known else NA,
                evidence="effective rows only: actual, delta, cosine, amplitude_ratio, relative_norm_error, strictly_between, offgrid; rejected candidates are not applied",
                missing_auxiliary=NA)


def bucket(a,b):
    if a!=b:
        return "J2"
    if a[2]=="0":
        return "J5c"
    if a[3]=="0":
        return "J5b"
    return {"01":"J1","11":"J3","00":"J4","10":"J5a"}[a[:2]]


def machine(name,pred,obs,labels):
    m = pred["machine"]
    n = m["L"]
    states = [m["s0"]]
    for x in m["inputs"]:
        states.append(m["perms"][x][states[-1]])
    require(name==m["id"] and pack(m)==pack(obs["machine"]) and len(states)==n+1 and states==obs["states"]
            and set(obs["modes"])==set(MODES),"machine/input/target pairing "+name)
    codes,arms,traces,directions,precision = {},{},{},{},{}
    for mode in MODES:
        data = obs["modes"][mode]
        path = f"observed_details.json:$.cases.{name}.modes.{mode}"
        require(set(data["main"])==set(MAIN) and set(data["closed_loop_rollout"])==set(STRAT)
                and set(data["precision"])==set(BITS),"condition keys")
        closed,arms[mode],directions[mode] = {},{},{}
        for key in MAIN+STRAT+("float16","float32"):
            group = "main" if key in MAIN else "precision" if key in BITS else "closed_loop_rollout"
            arm = data[group][key]
            p = path+"."+group+"."+key
            arms[mode][key],closed[key] = roll(arm,n,p,key in STRAT)
            if key in STRAT:
                directions[mode][key] = direction(arm["logs"],key,p+".logs")
        for d,k in [("bfloat16","EB"),("float64","E0")]:
            require(data["precision"][d]==dict(arms[mode][k],logs_from_main=k),"precision alias")
        precision[mode] = {d:arms[mode][k]["success"] for d,k in zip(BITS,("EB","float16","float32","E0"))}
        codes[mode] = "".join(str(int(arms[mode][k]["success"])) for k in MAIN)
        replay = data["same_predecessor_replay"]
        require(len(replay)==n,"replay length")
        for i,r in enumerate(replay,1):
            require(r["step"]==i,"replay step")
            if "arms" not in r:
                require(r["status"]=="ref_nonfinite_unmatchable","missing replay")
                continue
            require(set(r["arms"])==set(STRAT+("none","bf16")) and
                    r["arms"]["bf16"]==data["main"]["EB"]["logs"][i-1] and
                    all(a["step"]==i for a in r["arms"].values()) and
                    all(r["arms"][s]["a"]==r["a"] for s in STRAT),"replay pairing")
        rp = path+".same_predecessor_replay"
        paired = [r for r in replay if "arms" in r]
        replay_stats = {k:trajectory([r["arms"][k] for r in paired],rp+"[*].arms."+k)
                        for k in STRAT+("none","bf16")}
        traces[mode] = dict(closed_loop_rollout=closed,
            same_predecessor_replay=cite(rp,recorded=trajectory(replay,rp),arms=replay_stats,
                                         unavailable=[r["step"] for r in replay if "arms" not in r]))
    require(precision[MODES[1]]==labels,"observed labels")
    a,b = map(codes.get,MODES)
    group = bucket(a,b)
    tests = {}
    for scope in (CROSS,)+MODES:
        modes = MODES if scope==CROSS else (scope,)
        eligible = group=="J1" if scope==CROSS else codes[scope].startswith("01")
        tests[scope] = {}
        for s in STRAT:
            missing = {k:"all_zero_shift" if arms[k][s]["all_zero_shift"] else "unmatchable"
                       for k in modes if not arms[k][s]["identifiable"]}
            valid = eligible and not missing
            tests[scope][s] = dict(eligible=eligible,is_j1=group=="J1",unavailable=missing,identifiable=valid,
                qualified_recovery=valid and all(arms[k][s]["success"] for k in modes))
    fields = dict(v_fix=a,v_free=b,bucket=group,tests=tests)
    require(pack(fields)==pack({k:obs[k] for k in fields}),"classification mismatch "+name)
    return dict(**fields,pairing=dict(machine_id=name,fp=m["fp"],input_sha256=sha(pack(m["inputs"])),
                target_sequence=states,modes=MODES,regimes=["closed_loop_rollout","same_predecessor_replay"]),
                conditions=arms,precision=precision,traces=traces,directions=directions)


def strategy(rows,scope,s):
    records = {k:r["tests"][scope][s] for k,r in rows.items()}
    eligible,valid,rec = [[k for k,v in records.items() if v[f]] for f in
                          ("eligible","identifiable","qualified_recovery")]
    breakdown = Counter("+".join(m for m in MODES if m in records[k]["unavailable"])
                        for k in eligible if k not in valid)
    status = ("identifiable_recovered" if rec else "identifiable_no_recovery" if valid else
              "eligible_but_unidentifiable" if eligible else "no_eligible")
    return dict(eligible_ids=eligible,eligible_count=len(eligible),identifiable_ids=valid,
                identifiable_count=len(valid),qualified_recovery_count=len(rec),recovered_ids=rec,
                unidentifiable_breakdown=dict(breakdown),test_status=status)


def summarize(rows):
    codes = ["".join(bits) for bits in product("01",repeat=4)]
    pairs = Counter((r["v_fix"],r["v_free"]) for r in rows.values())
    buckets = Counter(r["bucket"] for r in rows.values())
    return dict(sample_size=len(rows),joint={a:{b:pairs[a,b] for b in codes} for a in codes},
        buckets={k:buckets[k] for k in "J1 J2 J3 J4 J5a J5b J5c".split()},
        N_J1=buckets["J1"],joint_support=bool(buckets["J1"]),
        tests={scope:{s:strategy(rows,scope,s) for s in STRAT} for scope in (CROSS,)+MODES},
        **{mode:{c:sum(r[f]==c for r in rows.values()) for c in codes}
           for mode,f in zip(MODES,("v_fix","v_free"))})


def proxy(rows,preds,d):
    cells = {c:[] for c in ("TP","TN","FP","FN")}
    baselines = Counter()
    for k,r in rows.items():
        y = r["precision"]["free_running"][d]
        guess = preds[k]["ours"][d]
        cells[("T" if guess==y else "F")+("P" if guess else "N")].append(k)
        for method,v in preds[k]["baselines"].items():
            baselines[method] += int(v[d]==y)
    pos = len(cells["TP"]+cells["FN"])
    return dict(ids=cells,**{c:len(v) for c,v in cells.items()},n=len(rows),
                correct=len(cells["TP"]+cells["TN"]),always_pass=pos,always_fail=len(rows)-pos,
                majority=max(pos,len(rows)-pos),registered_baselines_correct=dict(baselines))


def differences(x,y,path="$"):
    if type(x)==type(y)==dict:
        return [v for k in sorted(set(x)|set(y)) for v in
                (differences(x[k],y[k],path+"."+k) if k in x and k in y else [path+"."+k])]
    return [] if pack(x)==pack(y) else [dict(path=path,recomputed=x,sealed=y)]


def results(rows,docs,audit,identity):
    p,o,_,sealed,spec = docs
    summary = summarize(rows)
    diff = differences(summary,sealed)
    if diff:
        audit["recomputation_diff"] = diff
        raise ValueError("score_summary mismatch")
    proxies = {d:proxy(rows,p["cases"],d) for d in BITS}
    tests = summary.pop("tests")
    traces = {i:r["traces"] for i,r in rows.items()}
    directions = {i:r["directions"] for i,r in rows.items()}
    evidence = {}
    for s,t in tests[CROSS].items():
        evidence[s] = {}
        for i in t["recovered_ids"]:
            arms = [traces[i][m]["closed_loop_rollout"][s]["steps"] for m in MODES]
            direction_ok = all(directions[i][m][s]["actual_direction"]=="deviates_from_rounding" for m in MODES)
            evidence[s][i] = dict(qualified_recovery=True,
                inference="exact_grid_not_required" if s=="cont_offgrid" else
                "direction_deviation_recorded" if direction_ok else "direction_mechanism_unidentified",
                by_mode={m:directions[i][m][s] for m in MODES},
                max_abs_finite_a=max((v["max_abs_finite_a"] for v in arms if v["max_abs_finite_a"]!=NA),
                                    key=lambda x:x["abs_value"],default=NA),
                tie_steps=sum(len(v["ties"]) for v in arms),nonfinite_steps=sum(len(v["nonfinite"]) for v in arms))
    hist = spec.splitlines()[6:9]
    historical = dict(source="refs/icml/specs/T03:spec.md lines 7-9, historical citations only",
                      historical_archive_t01_t02=hist[:2],historical_dev_t30=hist[2],numeric_limits=NOTE)
    unavailable = {s:{i:{m:traces[i][m]["closed_loop_rollout"][s]["steps"]["shift_classes"]
                          for m in MODES} for i in t["eligible_ids"] if i not in t["identifiable_ids"]}
                   for s,t in tests[CROSS].items()}
    failures = dict(historical=historical,non_support={g:[i for i,r in rows.items() if r["bucket"]==g]
                    for g in summary["buckets"] if g!="J1"},unidentifiable=unavailable,recoveries=evidence,
                    proxy_errors={d:{c:v["ids"][c] for c in ("FN","FP")} for d,v in proxies.items()},
                    prior_block="preflight_failure.json: original missing authorization, superseded by provenance ruling",
                    follow_up="J2: hold value history fixed and replace address weights. Large excursions: vary slope on same predecessor. Unmatched: preregister representable off-grid corrections. FN: revisit uniform leakage. FP: check reachable layouts and arithmetic premises.")
    stats = {}
    for regime in ("same_predecessor_replay","closed_loop_rollout"):
        for s in STRAT:
            samples = [t[m][regime]["arms"][s] if regime=="same_predecessor_replay" else t[m][regime][s]["steps"]
                       for t in traces.values() for m in MODES]
            stats.setdefault(regime,{})[s] = dict(
                tie_steps=sum(len(z["ties"]) for z in samples),
                nonfinite_steps=sum(len(z["nonfinite"]) for z in samples),
                max_abs_finite_a=max((z["max_abs_finite_a"] for z in samples if z["max_abs_finite_a"]!=NA),
                                     key=lambda x:x["abs_value"],default=NA))
    return dict(meta=dict(**identity,source="prospective_synthetic_automata",input_sha256=audit["input_sha256"],
                    condition_order=MAIN,device_summary=DEVICE,limits=NOTE,missing_auxiliary=NA,
                    scope="Finite paired trajectories only. J2 is disagreement, J5c explicit correction failure. No exclusivity, contraction, or significance claim.",
                    pairing="Single shared machine and states per case per score_machine. Arm identity inherited by key, no independent per-arm input hashes. Only replay shares aggregation input."),
                isolation_and_sealing_audit=audit,
                recomputed_from_sealed_details=dict(recomputation_diff=diff,tier1_functional_substitution=summary,
                    tier2_necessity_counterexamples=tests,frozen_static_proxy_audit=proxies,
                    machines={i:{k:v for k,v in r.items() if k not in ("traces","directions")} for i,r in rows.items()}),
                cited_sealed_observations_only=dict(cited_from_sealed_observation=True,
                    tier3_trajectory_stability_audit=traces,regime_summary=stats,strategy_perturbation_and_direction_evidence=directions,
                    sealing_metadata=[cite("binding.json:$",value=json.loads((SRC/"binding.json").read_bytes())),
                        cite("predict_details.json:$.meta",value=p["meta"]),cite("observed_details.json:$.meta",value=o["meta"])],
                    notes="Counts and extrema index cited logs. a is aggregate input, not hidden state. Missing state, tie multiplicity and auxiliary fields: "+NA),
                historical_reference_isolated=historical,failures_and_counterexamples=failures)


def analyze(out,docs,audit,identity,rebuild=False,verify=False):
    cp = out/"checkpoints"
    machines = cp/"machines"
    machines.mkdir(parents=True,exist_ok=True)
    stage = cp/"stage0_verified.json"
    paths = sorted(machines.glob("*.json"))
    if stage.exists() or paths:
        for file in [stage]+paths:
            old = json.loads(file.read_bytes())["identity"]
            require(old["blind_binding_sha256"]==identity["blind_binding_sha256"],"batch mismatch")
            require(old==identity or rebuild,"version changed: --rebuild-checkpoints required")
        if rebuild:
            for file in paths:
                file.unlink()
            stage.unlink()
    record = dict(identity=identity,audit=audit)
    if not stage.exists():
        save(stage,record)
    require(json.loads(stage.read_bytes())==record,"stage checkpoint mismatch")
    p,o,l,_,_ = docs
    rows = {}
    reused = 0
    require({x.stem for x in machines.glob("*.json")}<=set(p["cases"]),"foreign checkpoint")
    for name in sorted(p["cases"]):
        path = machines/(name+".json")
        if path.exists():
            cached = json.loads(path.read_bytes())
            row = cached["row"]
            require(cached["identity"]==identity and row["pairing"]["machine_id"]==name
                    and sha(pack(row))==cached["row_sha256"],"checkpoint damage")
            reused += 1
        else:
            require(not verify,"missing checkpoint")
            row = machine(name,p["cases"][name],o["cases"][name],l[name])
            save(path,dict(identity=identity,row=row,row_sha256=sha(pack(row))))
        rows[name] = row
    data = pack(results(rows,docs,audit,identity))+b"\n"
    target = out/"results.json"
    if verify:
        require(target.read_bytes()==data,"non-idempotent result")
    else:
        atomic(target,data)
    return reused


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    for arg in ("prospective-dir","out-dir","handback-dir"):
        parser.add_argument("--"+arg,type=Path,required=True)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--verify-idempotent",action="store_true")
    flags.add_argument("--rebuild-checkpoints",action="store_true")
    args = parser.parse_args()
    out = args.out_dir
    require(out.resolve()==Path(__file__).resolve().parent and args.prospective_dir==SRC and
            args.handback_dir.resolve()==(ROOT/"handbacks").resolve(),"directory")
    audit = {}
    try:
        docs = preflight(SRC,out,audit)
        identity = dict(blind_binding_sha256=audit["copy_sha256"],spec_sha256=SPEC,
                        analyzer_sha256=sha(Path(__file__).read_bytes()))
        reused = analyze(out,docs,audit,identity,args.rebuild_checkpoints,args.verify_idempotent)
        cp = sorted((out/"checkpoints").rglob("*.json"))
        inventory = {str(f.relative_to(out)):sha(f.read_bytes()) for f in cp}
        metrics = dict(device_summary=DEVICE,note=NOTE,checkpoints_reused=reused,
            verify_idempotent=args.verify_idempotent,checkpoint_sha256=inventory,checkpoint_manifest_sha256=sha(pack(inventory)),
            file_sha256={k:sha((out/k).read_bytes()) for k in ("results.json","blind_binding.json","analyze_blind.py")},
            json_bytes=(out/"results.json").stat().st_size,checkpoint_bytes=sum(f.stat().st_size for f in cp),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_seconds=time.perf_counter()-start)
        save(out/"run_metrics.json",metrics)
        print(pack({k:v for k,v in metrics.items() if k!="checkpoint_sha256"}).decode())
    except Exception as exc:
        save(out/"verification_failure.json",dict(status="blocked",human_review_required=True,
            reason=repr(exc),audit=audit,wall_seconds=time.perf_counter()-start))
        raise


if __name__=="__main__":
    main()

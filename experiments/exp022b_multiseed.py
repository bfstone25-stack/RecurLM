"""exp022多种子(发现7纪律): 每(scale,arm)跑3种子, 报mean±std, vanilla-vs-ltm差距带误差棒."""
import json, time, numpy as np, sys
sys.path.insert(0, "/home/frankstone/Projects/RecurLM/experiments")
import exp022b_arch_ladder as e
SEEDS=[2025,7,42]
res={}
for (d,L) in [(64,2),(128,4),(256,6)]:
    for arm in ("vanilla","ltm"):
        accs=[]
        for s in SEEDS:
            a,_=e.run(d,L,arm=="ltm",seed=s); accs.append(a)
            print(f"[ms] d{d}L{L}-{arm} seed{s}: {a:.3f}",flush=True)
        arr=np.array(accs); res[f"d{d}L{L}-{arm}"]={"mean":round(float(arr.mean()),4),"std":round(float(arr.std()),4),"accs":[round(x,3) for x in accs]}
print("EXP022_MS_RESULT",json.dumps(res))
# 差距带误差棒
for (d,L) in [(64,2),(128,4),(256,6)]:
    v=res[f"d{d}L{L}-vanilla"]; l=res[f"d{d}L{L}-ltm"]
    gap=l["mean"]-v["mean"]; se=(v["std"]**2/3+l["std"]**2/3)**0.5
    print("[GAP] d%dL%d: ltm-vanilla=%+.3f +/- %.3f  %s" % (d, L, gap, se, "REAL" if abs(gap)>2*se else "noise"), flush=True)
print("EXP022_MS_DONE",flush=True)

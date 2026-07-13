import sys, json, numpy as np
sys.path.insert(0, "/home/frankstone/Projects/RecurLM/experiments")
import exp022_arch_ladder as e
res={}
for arm in ("vanilla","ltm"):
    accs=[]
    for s in [11,13]:
        a,_=e.run(256,6,arm=="ltm",seed=s); accs.append(a)
        print(f"[d256+] {arm} seed{s}: {a:.3f}",flush=True)
    res[arm]=accs
print("EXTRA_DONE",json.dumps(res),flush=True)

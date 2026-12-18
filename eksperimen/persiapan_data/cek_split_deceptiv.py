import sys, os
root = sys.argv[1]
gens = ["Real","HunyuanVideo","Open-Sora","Veo3-T2V"]
kats = ["Firefighter","Soldier","Weather"]
def baca(g,k,s):
    p = os.path.join(root,g,k,"splits",s+".txt")
    if not os.path.exists(p): return None
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
for k in kats:
    ref = {s: baca("Real",k,s) for s in ["train","val","test"]}
    lepas = all(not (set(ref[a]) & set(ref[b])) for a,b in [("train","val"),("train","test"),("val","test")])
    print(f"[{k}] Real train/val/test = {len(ref['train'])}/{len(ref['val'])}/{len(ref['test'])}; saling lepas: {lepas}")
    for g in gens[1:]:
        for s in ["train","val","test"]:
            x = baca(g,k,s)
            if x is None: print(f"   {g} {s}: (tidak ada)"); continue
            print(f"   {g} {s}: {len(x)} identik dengan Real: {x==ref[s]}")

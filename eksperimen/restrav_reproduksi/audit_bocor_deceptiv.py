import sys, h5py, numpy as np
f = h5py.File(sys.argv[1])
lab = f['label'][:]; gen = [x.decode() if isinstance(x, bytes) else x for x in f['generator'][:]]
pid = [x.decode() if isinstance(x, bytes) else x for x in f['pair_id'][:]]
spl = [x.decode() if isinstance(x, bytes) else x for x in f['split'][:]]
cls = f['cls'][:].astype('f4')[:, 0, :]          # CLS frame pertama
cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
idx = [i for i in range(len(pid)) if gen[i] == 'Real']
d = {}
for i in idx:
    k, n = pid[i].split('/'); d[(k, int(n))] = (i, spl[i])
rng = np.random.RandomState(0)
same, cross, acak = [], [], []
for (k, n), (i, s) in d.items():
    if (k, n + 1) in d:
        j, s2 = d[(k, n + 1)]
        c = float(cls[i] @ cls[j]); (same if s == s2 else cross).append(c)
keys = list(d); 
for _ in range(5000):
    a, b = rng.choice(len(keys), 2, replace=False)
    if keys[a][0] == keys[b][0]: acak.append(float(cls[d[keys[a]][0]] @ cls[d[keys[b]][0]]))
def r(x): return f"n={len(x)} rata={np.mean(x):.3f} median={np.median(x):.3f} p90={np.percentile(x,90):.3f}"
print("Real, klip bernomor berurutan (n,n+1) yang keduanya ada di manifes:")
print("  satu split :", r(same)); print("  beda split :", r(cross)); print("  acak (kategori sama):", r(acak))
# nearest neighbour lintas split: test vs train+val (hanya Real)
tr = [i for i in idx if spl[i] != 'test']; te = [i for i in idx if spl[i] == 'test']
S = cls[te] @ cls[tr].T; mx = S.max(1)
print("Real test -> tetangga terdekat di train/val: rata max-cos =", round(float(mx.mean()), 3), " p90 =", round(float(np.percentile(mx, 90)), 3), " >0.95:", int((mx > 0.95).sum()), "dari", len(te))
Str = cls[tr][:400] @ cls[tr][:400].T; np.fill_diagonal(Str, -1)
print("pembanding: Real train -> tetangga terdekat di train: rata max-cos =", round(float(Str.max(1).mean()), 3))

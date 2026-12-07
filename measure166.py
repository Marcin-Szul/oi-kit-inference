from pathlib import Path
import math,array
def read(p):
    return array.array('f',p.read_bytes())
def diff(a,b):
    if len(a)!=len(b): return float('inf'),0,0
    d=[x-y for x,y in zip(a,b)]
    return math.sqrt(sum(x*x for x in d)/sum(y*y for y in b)),sum(x!=0 for x in d),max(map(abs,d))
for p in sorted(Path('/tmp').glob('candle-*-out.bin')):
    match='blk.0.*.weight' if '-mm' in p.name else '[QK]cur-0'
    a=read(p)
    candidates=sorted((diff(a,read(q)),q) for q in Path('/tmp').glob(f'ref-{match}-out.bin'))
    if candidates and math.isfinite(candidates[0][0][0]):
        ds,q=candidates[0]
        inp=q.with_name(q.name.replace('-out','-in'))
        print(p.name,q.name,'input (L2, unequal, max)',diff(read(p.with_name(p.name.replace('-out','-in'))),read(inp)) if inp.exists() else 'unavailable','output',ds)
    else: print(p.name,'no matched shape',[(x.name,len(read(x))) for x in Path('/tmp').glob('ref-*-out.bin')])

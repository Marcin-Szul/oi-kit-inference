import heapq, math, sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from compare import get
root=Path(sys.argv[2])
assert (root/'candle/prompt.txt').read_text()=='151644,872,198,7985,264,2805,3364,911,264,8251,879,13719,264,1376,13,151645,198,151644,77091,198'
ok=True
for i,(a,b) in enumerate(zip(get(root/'candle'),get(root/'reference.safetensors'),strict=True)):
    aa=sum(x*x for x in a); bb=sum(y*y for y in b)
    rel=math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/bb)
    cos=sum(x*y for x,y in zip(a,b))/math.sqrt(aa*bb)
    top=heapq.nlargest(5,range(len(a)),key=a.__getitem__); truth=heapq.nlargest(5,range(len(b)),key=b.__getitem__)
    overlap=len(set(top)&set(truth))
    passed=rel<=0.02 and cos>=0.999 and overlap>=4 and top[0]==truth[0]
    print(i+1, rel,cos,overlap,top[0],truth[0],sum(x!=y for x,y in zip(a,b)),passed)
    ok &= passed
assert ok

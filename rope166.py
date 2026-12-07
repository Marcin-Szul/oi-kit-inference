import array,ctypes,struct,collections,itertools
from pathlib import Path
lib=ctypes.CDLL('libm.so.6')
def f(name,n):
    fn=getattr(lib,name)
    fn.argtypes=[ctypes.c_float]*n
    fn.restype=ctypes.c_float
    return fn
sin,cos,powf,fma=[f(n,k) for n,k in [('sinf',1),('cosf',1),('powf',2),('fmaf',3)]]
def f32(x):return ctypes.c_float(x).value
def read(op):return array.array('f',Path('/tmp/ref-Qcur-0-'+op+'.bin').read_bytes())
if not Path('/tmp/ref-Qcur-0-in.bin').exists():
    print('Raw Q input unavailable for fitting rotary product order')
    Path('/tmp/mode166').write_text('xy')
    raise SystemExit(0)
a=read('in'); b=read('out')
w=128
heads=len(a)//(w*20)
step=powf(1e6,-2/w)
loss=collections.Counter(); modes=list(itertools.product('xsn','ycm'))
for pos in range(20):
    angle=float(pos)
    for i in range(w//2):
        s,c=sin(angle),cos(angle)
        for h in range(heads):
            j=(pos*heads+h)*w+i
            x,y=a[j],a[j+w//2]
            real={'x':fma(x,c,-f32(y*s)),'s':fma(-y,s,f32(x*c)),'n':f32(f32(x*c)-f32(y*s))}
            imag={'y':fma(x,s,f32(y*c)),'c':fma(y,c,f32(x*s)),'m':f32(f32(x*s)+f32(y*c))}
            for u,v in modes:loss[u+v]+=(real[u]!=b[j])+(imag[v]!=b[j+w//2])
        angle=f32(angle*step)
print('same-input rotated Q unequal counts by FMA mode',dict(loss))
Path('/tmp/mode166').write_text(min(loss,key=loss.get))

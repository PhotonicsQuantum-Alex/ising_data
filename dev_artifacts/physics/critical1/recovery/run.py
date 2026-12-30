"""Extend frozen critical1 raw sweep, keeping original source and results immutable."""
import sys, os, subprocess, time, json, resource, traceback
from pathlib import Path
folder=Path(__file__).resolve().parent
src=folder.parents[3]/'scripts/analysis'
sys.path.insert(0,str(src))
import critical_check as cc
# Preserve exact bit masks above signed 64-bit width.
original=Path(src/'critical_check.py').read_text()
patched=original.replace('(1<<pts)','(1<<pts.astype(object))').replace('1<<p)','1<<p.astype(object))').replace('1<<q)','1<<q.astype(object))').replace('diag=t**k*(1-a*a)**(k-(masks&1))','diag=t**k*(1-a*a)**(k-(masks&1).astype(int))')
exec(compile(patched,str(src/'critical_check.py'),'exec'),cc.__dict__)
cases=json.loads((folder/'design.json').read_text())['cases']
out=Path(sys.argv[1]) if len(sys.argv)>1 else folder
out.mkdir(exist_ok=True,parents=True)
files=[folder/'design.json',Path(__file__).resolve(),src/'critical_check.py']
info=dict(start=time.time(),command=[sys.executable,*sys.argv],python=sys.version,
          numpy=cc.np.__version__,scipy=cc.scipy.__version__,platform=cc.platform.platform(),
          git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=folder,text=True).strip(),
          fingerprints={p.name:cc.digest(p) for p in files},threads=1)
with (out/'raw.jsonl').open('x') as f:
    for w,b in cases:
        item=dict(width=w,b=b,**cc.controls(w),cpu_start=time.process_time())
        try:
            if time.process_time()>85:
                item.update(status='skipped',reason='CPU budget')
            else:
                ev=item['even']=cc.solve(w,b,0)
                od=item['odd']=cc.solve(w,b,1)
                gamma=cc.np.log(ev['root']/od['root'])
                item.update(gamma=gamma,scaled=gamma*w*w,status='completed')
                if max(ev['residual'],od['residual'])>1e-10:
                    raise ArithmeticError('residual')
        except Exception:
            item.update(status='failed',reason=traceback.format_exc())
        item['cpu_end']=time.process_time()
        print(json.dumps(item),file=f,flush=True)
        print(w,b,item['status'],item.get('scaled'),item['cpu_end'],flush=True)
info.update(end=time.time(),cpu=time.process_time(),peak_KiB=resource.getrusage(0).ru_maxrss,
            sha256=cc.digest(out/'raw.jsonl'))
with (out/'runtime.json').open('x') as f:
    json.dump(info,f,indent=2)

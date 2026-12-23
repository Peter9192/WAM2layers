"""Three definitions of unexplained water, all backward, on the moves of design C."""
import sys
from pathlib import Path
import numpy as np
C=Path.home()/"wam2layers/council/designs/C/prototype"; sys.path.insert(0,str(C))
from moves import changes, make_moves
class Back:
    def __init__(s, how): s.how, s.t, s.o = how, 0, dict(tagged=0,found=0,edge=0,unexplained=0)
    def step(s, m, tag):
        r = m.reversed(); s.t = s.t + 0*r.before
        new = tag*r.from_ground
        t = s.t
        van = np.maximum(-m.unexplained,0)
        if s.how=="spread": ch, edge = changes(t, r, "like its surroundings")
        else: ch, edge = changes(t, r)
        out = t + sum(ch.values()) + new
        un = -ch["unexplained"].sum(0)
        if s.how=="net":   # water that vanished took no tag along
            big = out*m.before/(m.before-van); un = un-(big-out).sum(0); out = big
        s.t = out; o=s.o
        o["tagged"]=o["tagged"]+new.sum(0); o["found"]=o["found"]-ch["to ground"].sum(0)
        o["edge"]=o["edge"]+edge; o["unexplained"]=o["unexplained"]+un
    def show(s):
        T=s.o["tagged"].sum(); d={k:v.sum()/T for k,v in s.o.items() if k!="tagged"}; d["air"]=s.t.sum()/T
        return {k:f"{100*v:.1f}%" for k,v in d.items()}, f"sum-1 {sum(d.values())-1:.0e}"
def misplaced(a,b): return abs(a/a.sum()-b/b.sum()).sum()/2

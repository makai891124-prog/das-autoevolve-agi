from pathlib import Path
import sys
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root))

import ast
import csv
from itertools import chain
p = root / "das_autoevolve" / "immutable_eval_harness.py"
f = next(x for x in ast.parse(p.read_text(encoding="utf-8-sig")).body
         if isinstance(x, ast.FunctionDef) and x.name=="build_disjoint_ood_chunk_spans")
# Compile only this local pure function with annotations postponed.
namespace = {}
exec("from __future__ import annotations\n"+ast.unparse(f), namespace)
for L in (1, 128, 256):
    s,q = namespace[f.name](L)
    def positions(a):
        return set(chain.from_iterable(range(i,j+1) for i,j in a))
    assert not positions(s)&positions(q) and len(set(s))==4 and len(s)==6
    print(L, len(positions(s)), len(positions(q)))
d = [9,-3,-3,-3]
assert max(0,sum(d)/4)==0 and sum(max(0,x) for x in d)/4==2.25
rows = list(csv.DictReader((root / "results/results.tsv").read_text(encoding="utf-8-sig").splitlines(),delimiter="\t"))
a,b = rows[-2:]
assert len(rows)==11 and b["parent_id"]==a["genome_id"]
print("G10 vs G9", {k:round(float(b[k])-float(a[k]),5) for k in
      ("val_ppl","test_ppl","ood_post_loss","anchor_forget_ppl","rust_tok_s")})
if "--moe" in sys.argv:
    import torch as t
    from das_autoevolve.evolvable_core import EvolvedTensegrityMoE
    t.manual_seed(73)
    model = EvolvedTensegrityMoE(8,2,2,8,0.88,True,1.2).eval()
    x=t.randn(1,16,8)
    x[:,8:]=x[:,7:8].clone()
    y=x.clone()
    y[:,8:]=100*t.randn_like(y[:,8:])
    for skip in (.88,0):
        model.metabolic_skip_ratio=skip
        delta=(model(x)[:,:8]-model(y)[:,:8]).abs().max().item()
        print("skip, frozen prefix max change",skip,delta)
        assert delta>1e-5 if skip else delta<1e-6

    from das_autoevolve.evolvable_core import OrthogonalTTTAdapter
    adapter=OrthogonalTTTAdapter(8,2,1)
    adapter.active=adapter.levy_directional=True
    adapter.anchor_Q=t.eye(8)[:,1:2]
    adapter.episode_dir=t.eye(8)[:,:1]
    adapter.episode_anchor_dir_max=t.tensor(.2)
    adapter.fast_bias.fill_(1)
    x=t.zeros(1,2,8)
    x[0,1,0]=1
    a=adapter.forward_delta_logits(x)
    b=adapter.forward_delta_logits(-x)
    delta=(a[0,0]-b[0,0]).abs().max().item()
    print("directional suffix bias",delta)
    assert delta>.99

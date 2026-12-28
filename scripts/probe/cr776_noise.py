import json,torch
from transformers import Qwen3_5MoeForConditionalGeneration as M
m=M.from_pretrained("hf2",dtype=torch.float32).eval()
def run(ids):
    with torch.no_grad(): return m(input_ids=torch.tensor([ids])).logits[0]
def dist(a,b):
    a,b=a.log_softmax(-1),b.log_softmax(-1); top=b.topk(40).indices; return (a.gather(1,top)-b.gather(1,top)).abs().mean(-1)
D={n:json.load(open(n+".json")) for n in("bf16","q8_0","q4_k")}; base={}
for n,d in D.items():
    ids=d["prompt_ids"]+d["ids"][:-1]; k=len(d["prompt_ids"])-1; base[n]=run(ids)[k:]; g=torch.frombuffer(bytearray(open(n+".json.logits","rb").read()),dtype=torch.float32).reshape(len(d["ids"]),-1); print("Cozy",n,"place by place:",[round(x,2) for x in dist(g,base[n]).tolist()])
keep={k:v.clone() for k,v in m.state_dict().items()}
def q8(w): # ggml's Q8_0: blocks of 32, the largest value on 127
    x=w.reshape(-1,32); s=x.abs().amax(-1,keepdim=True)/127; s[s==0]=1; return ((x/s).round()*s).reshape(w.shape)
names=[k for k in keep if "visual" not in k and "layers." in k and keep[k].dim()>=2 and keep[k].shape[-1]%32==0 and not k.endswith(("mlp.gate.weight","expert_gate.weight","in_proj_a.weight","in_proj_b.weight","conv1d.weight"))]
for what in ("Q8_0's rounding",)+tuple(f"noise of 0.5 percent, seed {s}" for s in range(3)):
    if what[0]!="Q": torch.manual_seed(int(what[-1]))
    m.load_state_dict({k:(q8(v) if what[0]=="Q" else v+torch.randn_like(v)*v.pow(2).mean().sqrt()*.0054) if k in names else v for k,v in keep.items()})
    d=D["q8_0"]; ids=d["prompt_ids"]+d["ids"][:-1]; r=run(ids)[len(d["prompt_ids"])-1:]; x=dist(r,base["q8_0"]); print("Transformers with",what,"from itself:",round(x.mean().item(),3),[round(y,2) for y in x.tolist()])
    if what[0]=="Q": g=torch.frombuffer(bytearray(open("q8_0.json.logits","rb").read()),dtype=torch.float32).reshape(16,-1); y=dist(g,r); print("Cozy's q8_0 from Transformers with the same rounding:",round(y.mean().item(),3),[round(z,2) for z in y.tolist()])

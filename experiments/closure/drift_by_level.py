# Tree: tip = 1+d ; joint = (1+d_joint)/(sum of children). Each node has its own small drift d = eps*e^{i*phase}.
import cmath, math, random
def build(shape):            # shape: 'T' tip, or list of child shapes
    return shape
def value(node, drift):      # drift: function(node-id) -> complex; ids assigned in walk
    pass
def walk(shape, eps, phases, path=()):
    d = eps*cmath.exp(1j*phases[path])
    if shape=='T': return 1+d
    return (1+d)/sum(walk(c,eps,phases,path+(i,)) for i,c in enumerate(shape))
def nodes(shape, path=(), depth=0, share=1.0):
    yield path, depth, share
    if shape!='T':
        # share of each child in this joint's sum, at exact values
        vals=[exact(c) for c in shape]; tot=sum(vals)
        for i,c in enumerate(shape):
            yield from nodes(c, path+(i,), depth+1, share*vals[i]/tot)
def exact(shape):
    return 1 if shape=='T' else 1/sum(exact(c) for c in shape)
def first_order(shape, eps, phases):
    return 1+sum(((-1)**dep)*w*eps*cmath.exp(1j*phases[p]) for p,dep,w in nodes(shape))
def sym(n,depth): return 'T' if depth==0 else [sym(n,depth-1)]*n
shapes={'2-way, depth 2':sym(2,2),'3-way, depth 2':sym(3,2),'2-way, depth 4':sym(2,4),
        'asym 1/2+1/4+1/4':[['T','T'],['T']*4,['T']*4],'asym deep':[['T','T'],[[['T','T'],['T','T']]]*4,[[['T','T'],['T','T']]]*4]}
random.seed(0); eps=0.01
for name,s in shapes.items():
    assert exact(s)==1 or abs(exact(s)-1)<1e-12
    ph={p:random.uniform(0,2*math.pi) for p,_,_ in nodes(s)}
    ex=walk(s,eps,ph); fo=first_order(s,eps,ph)
    print(f'{name:18} exact-1={abs(ex-1):.5f}  first-order error={abs(ex-fo):.2e}')
# level weights: total |weight| per level
for name,s in shapes.items():
    lv={}
    for p,dep,w in nodes(s): lv.setdefault(dep,[]).append(w)
    print(name, {d:(len(ws), round(sum(ws),3)) for d,ws in lv.items()})
# random phases everywhere: mean |root drift|/eps over many trials, and contribution by level
print('random phases, 2000 trials each: mean |closure-1|/eps')
for depth in (1,2,3,4,5):
    s=sym(2,depth); tot=0
    for _ in range(2000):
        ph={p:random.uniform(0,2*math.pi) for p,_,_ in nodes(s)}
        tot+=abs(walk(s,eps,ph)-1)/eps
    print(' 2-way depth',depth, round(tot/2000,3))

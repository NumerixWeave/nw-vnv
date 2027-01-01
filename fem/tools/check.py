"""Check proposed cases, paths and pilot HEX8 geometry. --native adds installed TiFEM ConfigLoader validation."""
import sys,json,math,yaml
from pathlib import Path
import numpy as np
from itertools import product
from collections import Counter
root=Path(__file__).resolve().parents[1]
cat=json.loads((root/'catalog.json').read_text())
class Strict(yaml.SafeLoader):pass
def to_map(loader,node,deep=False):
    data=yaml.SafeLoader.construct_mapping(loader,node,deep)
    if len(data)!=len(node.value):raise ValueError('duplicate key')
    return data
Strict.add_constructor('tag:yaml.org,2002:map',to_map)
def load(path):
    return yaml.load(path.read_text(),Loader=Strict)
refs=set()
seen=set()
for path in sorted((root/'cases').glob('*.yaml')):
    c=load(path)
    assert c['id']==path.stem and c['id'] not in seen
    assert c['baseline_commit']==cat['revision'] and c['qualification_authorized'] is False
    assert c['status']=='NOT_RUN' and c.get('parameters') and c['proposed_acceptance']
    assert all(c[x] for x in ['model','objective','reference','prerequisites','study','extraction','sources'])
    if 'parent_case' in c:assert c['parent_case'] in cat['case_ids']
    for k,url in c['sources'].items():assert url==cat['sources'][k][1]
    refs.update(c['solver_inputs']);seen.add(c['id'])
assert seen==set(cat['case_ids']) and len(seen)==25
assert refs=={str(x.relative_to(root)) for x in (root/'inputs').glob('*.yaml')}
def check_mesh(m,d):
    xyz={}; cells=[]; sets={}
    for l in m.read_text().splitlines():
        if l.startswith('*'):
            section=l.split(',')[0]
            if section=='*Nset':name=l.split('=')[-1];sets[name]=[]
            continue
        parts=l.split(',')
        if section=='*Node': xyz[int(parts[0])]=list(map(float,parts[1:]))
        if section=='*Element':cells.append(list(map(int,parts[1:])))
        if section=='*Nset':sets[name].extend(map(int,parts))
    assert all(a and set(a)<=xyz.keys() for a in sets.values())
    for b in d['boundary_conditions']['dirichlet']+d['boundary_conditions'].get('loads',[]):assert b['region'] in sets
    corners=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    X=np.array([[xyz[u] for u in c] for c in cells])
    for q in product([-1/math.sqrt(3),1/math.sqrt(3)],repeat=3):
        grad=np.column_stack([corners[:,i]*np.prod(np.delete(1+corners*q,i,axis=1),axis=1)/8 for i in range(3)])
        assert np.all(np.linalg.det(X.transpose(0,2,1)@grad)>0)
    print(m.name,len(cells),'positive HEX8 elements at all 8 quadrature points')
if '--native' in sys.argv:from tifem.Sim_managers.config.loader import ConfigLoader
missing=[]
for f in sorted(refs):
    d=load(root/f)
    assert d['name']==Path(f).stem
    if '--native' in sys.argv:ConfigLoader.load(root/f)
    m=root/d['mesh']['file']
    if m.name in ('V01.inp','V03.inp','N01.inp','N03.inp','N04.inp'):check_mesh(m,d)
    elif not m.exists():missing.append(m.name)
print('External mesh dependencies:',', '.join(sorted(set(missing))) or 'none')
print(len(seen),'case specifications and',len(refs),'decks checked. No solver executed.')

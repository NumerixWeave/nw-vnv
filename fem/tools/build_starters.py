"""Rebuild proposed HEX8 pilot inputs and meshes. Requires PyYAML and numpy.
Example: python tools/build_starters.py 2 --out work/level2
Use a new destination for each level. No TiFEM installation required.
"""
import argparse,math
from pathlib import Path
from collections import defaultdict
import numpy as np
import yaml
P=argparse.ArgumentParser(description=__doc__)
P.add_argument('refine',type=int,choices=[1,2,4,8,16])
P.add_argument('--out',required=True,type=Path)
P.add_argument('--case',choices=['N01','V01','N03','N04_pilot','V03'],action='append',help='build this case only (repeatable)')
args=P.parse_args()
s=args.refine
want=args.case or ['N01','V01','N03','N04_pilot','V03']
out=args.out
for sub in ('inputs','meshes'): (out/sub).mkdir(parents=True,exist_ok=True)
def block(name,nx,ny,nz,position,tag,load=None):
    nodes={}; sets=defaultdict(list); elems=[]; forces=defaultdict(lambda: np.zeros(3))
    def node(i,j,k): return 1+i+(nx+1)*(j+(ny+1)*k)
    for k in range(nz+1):
        for j in range(ny+1):
            for i in range(nx+1):
                u=node(i,j,k)
                nodes[u]=np.array(position(i/nx,j/ny,k/nz))
                for label,enabled in tag(i,j,k,nx,ny,nz).items():
                    if enabled: sets[label].append(u)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                c=[node(i+a,j+b,k+d) for d in (0,1) for a,b in ((0,0),(1,0),(1,1),(0,1))]
                elems.append(c)
                if load=='plate' and k==nz-1:
                    face=c[4:]
                    # Consistent force for planar bilinear face by 2 x 2 quadrature
                    q=np.array([nodes[u] for u in face])
                    for a in (.5-.5/math.sqrt(3),.5+.5/math.sqrt(3)):
                        for b in (.5-.5/math.sqrt(3),.5+.5/math.sqrt(3)):
                            da=(1-b)*(q[1]-q[0])+b*(q[2]-q[3])
                            db=(1-a)*(q[3]-q[0])+a*(q[2]-q[1])
                            jac=np.cross(da,db)[2]
                            assert jac>0
                            for u,N in zip(face,[(1-a)*(1-b),a*(1-b),a*b,(1-a)*b]):
                                forces[u][2]-=1e6*jac*N/4
                if load=='bore' and i==0:
                    # Pressure into solid on chordal bore, ordered by increasing polar angle.
                    dx,dy,_=nodes[c[3]]-nodes[c[0]]
                    dz=nodes[c[4]][2]-nodes[c[0]][2]
                    for u in [c[0],c[3],c[4],c[7]]: forces[u]+=1e6*dz*np.array([dy,-dx,0])/4
    if load=='bore': assert np.allclose(sum(forces.values()),[100.,100.,0])
    if load=='plate':
        area=.5*ny*math.sin(math.pi/(2*ny))*(3.25*2.75-2)
        assert np.allclose(sum(forces.values()),[0,0,-1e6*area])
    loads=[]
    for u,f in forces.items():
        region=f'node{u}';sets[region].append(u)
        loads.append(dict(type='traction',region=region,value=f.tolist()))
    with (out/'meshes'/f'{name}.inp').open('w') as w:
        w.write('*Heading\n'+name+'\n*Node\n')
        for u,x in nodes.items():w.write(str(u)+', '+', '.join(f'{v:.16g}' for v in x)+'\n')
        w.write('*Element, type=C3D8, elset=bulk\n')
        for i,c in enumerate(elems):w.write(', '.join(map(str,[i+1]+c))+'\n')
        for k,ids in sets.items():
            w.write('*Nset, nset='+k+'\n')
            for i in range(0,len(ids),12):w.write(', '.join(map(str,ids[i:i+12]))+'\n')
    print(name,len(nodes),'nodes',len(elems),'elements',len(loads),'nodal loads')
    return loads
def bc(r,c,v=0.,field='displacement'):
    b=dict(field=field,region=r,value=v)
    if c:b['components']=list(c)
    return b
def base(name,bc_list,loads=None):
    return dict(name=name,mesh=dict(file='meshes/'+name+'.inp',element_type='hex8',dim=3,scale_factor=1.,integration='full'),
        physics=dict(mechanics=dict(enabled=True,formulation='small_strain',analysis_type='quasi_static')),
        materials=[dict(id=0,regions=[0],type='Elastic',Elastic=dict(E=210e9,nu=.3,rho=7800.))],
        boundary_conditions=dict(dirichlet=bc_list,loads=loads or []),
        solver=dict(time=dict(total=1.,n_steps=1,dt=1.),mechanical=dict(type='newton_krylov',linear_solver='cg',preconditioner='diagonal',rtol=1e-9,nk_krylov_maxiter=5000,maxiter=100)),
        output=dict(directory='results/'+name,frequency=1,fields=['displacement','stress','strain']),optimization=dict(ti_type='f64'))
def save(n,d):
    d['name']=n;d['output']['directory']='results/'+n
    (out/'inputs'/(n+'.yaml')).write_text('# Proposed TiFEM pilot. Read the matching cases/ file before use. SI units.\n'+yaml.safe_dump(d,sort_keys=False))
def cylinder(a,b,h):
    return lambda x,y,z: ((a[0]+x*(b[0]-a[0]))*math.cos(y*math.pi/2),(a[1]+x*(b[1]-a[1]))*math.sin(y*math.pi/2),z*h)
if 'N01' in want:
    load=block('N01',4*s,12*s,2*s,cylinder((2,1),(3.25,2.75),.6),
        lambda i,j,k,m,n,l:dict(plane_x=j==n,plane_y=j==0,outer=i==m,rim=i==m and 2*k==l,probe_d=i==j==0 and k==l),'plate')
    save('N01',base('N01',[bc('plane_x','x'),bc('plane_y','y'),bc('outer','xy'),bc('rim','z')],load))
if 'V01' in want:
    load=block('V01',4*s,16*s,1,cylinder((.01,.01),(.02,.02),.01),
        lambda i,j,k,m,n,l:dict(plane_x=j==n,plane_y=j==0,axial=True,bore=i==0),'bore')
    save('V01',base('V01',[bc('plane_x','x'),bc('plane_y','y'),bc('axial','z')],load))
if 'N03' in want:
    block('N03',5*s,1,1,lambda x,y,z:(.1*x,.01*y,.01*z),
        lambda i,j,k,m,n,l:dict(cold=i==0,hot=i==m,probe=5*i==4*m))
    ts=np.linspace(0,32,129)
    d=base('N03',[bc('cold',None,273.15,'temperature'),bc('hot',None,dict(type='tabular',table=[[float(t),273.15+100*math.sin(math.pi*t/40)] for t in ts]),'temperature')])
    d['physics']=dict(mechanics=dict(enabled=False),thermal=dict(enabled=True,initial_temperature=273.15))
    d['materials'][0].update(Elastic=dict(E=210e9,nu=.3,rho=7200.),Thermal=dict(specific_heat=440.5,conductivity=35.))
    d['solver']=dict(time=dict(total=32.,dt=.25,n_steps=128),thermal=dict(type='implicit',linear_solver='cg',rtol=1e-10))
    d['output'].update(fields=['temperature'],frequency=8)
    save('N03',d)
if 'N04_pilot' in want:
    block('N04',s,s,s,lambda x,y,z:(.01*x,.01*y,.01*z),lambda i,j,k,m,n,l:dict(x0=i==0,y0=j==0,z0=k==0,z1=k==l))
    d=base('N04',[bc('x0','x'),bc('y0','y'),bc('z0','z'),bc('z1','z',dict(type='tabular',table=[[0.,0.],[1.,3e-5],[2.,0.],[3.,-3e-5]]))])
    d['materials'][0].update(type='PowerLawSimp',Thermal=dict(specific_heat=460.,QT_factor=0.),Plastic=dict(sigma0=250e6,K=1e9,n=1.))
    d['solver']['time']=dict(total=3.,n_steps=60,dt=.05)
    d['output']['fields'].append('peeq')
    save('N04_pilot',d)
if 'V03' in want:
    block('V03',1,1,100*s,lambda x,y,z:(.01*x,.01*y,z),lambda i,j,k,m,n,l:dict(rollers=True,drive=k==0,free=k==l,gauge=2*k==l))
    d=base('V03',[bc('rollers','xy'),bc('drive','z',dict(type='tabular',table=[[float(t),math.sin(math.pi*t/4e-5)**2 if t<4e-5 else 0.] for t in np.linspace(0,4e-5,81)]+[[.00035,0.]]),'velocity')])
    d['physics']['mechanics'].update(analysis_type='explicit_dynamic',geometric_stiffness=False)
    d['solver']=dict(time=dict(total=.00035,dt=2.5e-7/s,n_steps=1400*s,integrator=dict(type='central_difference')),mechanical=dict(type='explicit_central_diff'))
    d['output'].update(fields=['displacement','stress','velocity'])
    save('V03',d)

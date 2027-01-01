"""Single proposed pilot. No automatic acceptance or performance claims."""
from pathlib import Path
import argparse,datetime
P=argparse.ArgumentParser(description=__doc__)
P.add_argument('case',choices=['N01','N03','N04_pilot','V01','V03'])
P.add_argument('--backend',choices=['cpu','cuda'],default='cpu')
P.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
a=P.parse_args()
import taichi as ti
import yaml
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.unified_manager import UnifiedSimManager
root=a.root.resolve()
deck=root/'inputs'/(a.case+'.yaml')
d=yaml.safe_load(deck.read_text())
d['mesh']['file']=str((root/d['mesh']['file']).resolve(strict=True))
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run=root/'runs'/a.case/(a.backend+'-'+stamp)
d['output']['directory']=str(run/'results')
ConfigLoader.from_dict(d)
ti.init(arch=getattr(ti,a.backend),default_fp=ti.f64,enable_fallback=False)
run.mkdir(exist_ok=False,parents=True)
(run/'resolved.yaml').write_text(yaml.safe_dump(d,sort_keys=False))
print('Run path',run,flush=True)
UnifiedSimManager(config=ConfigLoader.load(run/'resolved.yaml')).run()

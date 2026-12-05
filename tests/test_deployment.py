# Created by hanjunyi
"""Build/run a relocated Demo without any compiler/legacy project dependency."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class DeploymentTests(unittest.TestCase):
    def test_relocated_demo(self):
        with tempfile.TemporaryDirectory(prefix='q36-demo-deploy-') as temporary:
            destination=Path(temporary)/'demo'
            shutil.copytree(ROOT,destination,ignore=shutil.ignore_patterns('.git','archive','packed','runs','evidence','build','assets','__pycache__'))
            # Local hard links are regular independent file entries, not symlinks
            # to another project. A production copy contains these same bytes.
            shutil.copytree(ROOT/'assets',destination/'assets',copy_function=lambda a,b:__import__('os').link(a,b))
            subprocess.run([sys.executable,'-I',str(destination/'tools/build.py')],cwd=temporary,check=True)
            code=r'''
from pathlib import Path
import sys
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=str(args[0])
  if '/home/metachip/models' in p or 'A3B-Quant' in p or 'A3B-Compiler' in p or 'dlavm_simtool' in p:raise RuntimeError('External:'+p)
sys.addaudithook(guard)
from runtime.assets import Assets
from runtime.linear import CPULinear
from runtime.model import Decoder
a=Assets();d=Decoder(a,CPULinear(a),[0]);x=d.step_hidden(108386)
assert x.shape==(2048,)
'''
            subprocess.run([sys.executable,'-I','-c',code,str(destination)],cwd=temporary,check=True)
            self.assertFalse(any(p.is_symlink() for p in (destination/'assets').rglob('*')))

if __name__=='__main__':unittest.main()

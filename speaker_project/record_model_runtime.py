"""Record an operator-approved runtime/model tree; never called by packages."""
import argparse
from pathlib import Path
from model_package_protocol import sha,save


def record(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    if output.is_relative_to(root):raise ValueError('Inventory must be outside the artifact tree')
    files={};symlinks={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            if not p.resolve().is_relative_to(root):raise ValueError('Artifact symlink leaves approved tree')
            symlinks[p.relative_to(root).as_posix()]=str(p.readlink())
        elif p.is_file():
            files[p.relative_to(root).as_posix()]=sha(p)
    if not files:raise ValueError('Empty artifact')
    save(output,{'version':'operator-approved-tree-v2','files':files,'symlinks':symlinks})
    print(len(files),'artifact files and',len(symlinks),'internal symlinks pinned',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();record(a.root,a.output)

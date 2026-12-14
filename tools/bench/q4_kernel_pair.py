"""Recompile only the B580 table-based verify kernels in two private directories."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('build', type=Path)
args = parser.parse_args()
build = args.build.resolve()
source = Path(__file__).resolve().parents[2]


def command(target):
    return subprocess.check_output(['ninja', '-C', build, '-t', 'commands', target],
                                   text=True).splitlines()[-1]


link = shlex.split(command('b70-serve'))
link = link[2:link.index('&&', 2)]
for flag in (0, 1):
    root = build/f'unpack-{flag}'
    root.mkdir()
    kernels = root/'kernels'
    shutil.copytree(build/'kernels', kernels)
    for path in sorted(kernels.glob('q4_moe_M*_E256_T8_D2048_I512_SH4_TBL_U*.bin')):
        cmd = shlex.split(command('kernel_'+path.stem))
        cmd = cmd[cmd.index('compile')-1:]
        cmd[cmd.index('-out_dir')+1] = str(kernels)
        cmd[cmd.index('-options')+1] += f' -DQ4_VECTOR_UNPACK={flag}'
        subprocess.run(cmd, check=True, cwd=source)
    unit = root/'dir.cc'
    unit.write_text((build/'kernel_dir.cc').read_text().replace(str(build/'kernels'), str(kernels)))
    cmd = link.copy()
    cmd[cmd.index('-o')+1] = str(root/'b70-serve')
    cmd[cmd.index('libb70_kernel_dir.a')] = str(unit)
    cmd = [s for s in cmd if not s.startswith('-Wl,--dependency-file=')]
    subprocess.run(cmd, cwd=build, check=True)

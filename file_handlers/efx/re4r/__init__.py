"""Optional Windows source-build preview for EFX 3539837."""
import os
from importlib.util import find_spec
from pathlib import Path


def available():
    if os.name != 'nt' or os.environ.get('RE4R_DISABLE_STAGE') == '1' or find_spec('PIL') is None:
        return False
    folder = Path(__file__).resolve().parents[3] / 'build' / 're4r'
    return all((folder / ('re4_' + stem + '.dll')).is_file()
               for stem in ('actor12', 'distort12', 'gpu12', 'mesh10', 'strip12'))

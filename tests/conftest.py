"""Make the tests independent of mmdet3d.

``projects/mmdet3d_plugin/__init__.py`` imports mmdet3d. The modules tested
here need PyTorch only, so they are loaded from their files under the package
name ``fasionad_core``.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FASIONAD = ROOT / 'projects/mmdet3d_plugin/FASIONAD'
sys.path.insert(0, str(ROOT))


def load_file(name, path, package=False):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, str(path),
        submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def core():
    return load_file('fasionad_core', FASIONAD / 'modules/__init__.py',
                     package=True)


@pytest.fixture(scope='session')
def feedback():
    return load_file('fasionad_feedback', FASIONAD / 'feedback.py')


@pytest.fixture(scope='session')
def tool():
    """Load a script of tools/planning_qa by name."""
    return lambda name: load_file(f'planning_qa_{name}',
                                  ROOT / f'tools/planning_qa/{name}.py')

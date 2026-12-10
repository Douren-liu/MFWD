"""Build/install a wheel, then test it away from the repository working tree."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1')
        run([sys.executable, '-m', 'pip', 'wheel', str(repo), '--no-deps', '--no-index',
             '--no-build-isolation', '--wheel-dir', str(root)], env=env)
        target = root/'installed'
        run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
             '--target', str(target), str(next(root.glob('*.whl')))], env=env)
        env['PYTHONPATH'] = str(target)
        # The test file is loaded explicitly; the source package is not on sys.path.
        code = '''import importlib.util, pathlib, sys, unittest
import mfwd
assert pathlib.Path(mfwd.__file__).is_relative_to(pathlib.Path(sys.argv[2]))
spec = importlib.util.spec_from_file_location('integration', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(module))
if not result.wasSuccessful(): raise SystemExit(1)
'''
        run([sys.executable, '-c', code, str(repo/'tests/test_prepare_api_integration.py'), str(target)],
            cwd=root, env=env)
        run([sys.executable, str(repo/'examples/quickstart.py'), '--output', str(root/'demo')], cwd=root, env=env)
        print('PASS: installed-wheel preparation chain and offline inference demo outside source tree.')


if __name__ == '__main__':
    main()

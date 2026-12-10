"""Check Git-visible release files without initializing or changing this repo."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile


def check(root):
    root = Path(root).resolve()
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        # A temporary index evaluates .gitignore even before the first git init.
        subprocess.run(['git', 'init', '-q', str(temporary)], check=True, capture_output=True)
        git_dir = root/'.git' if (root/'.git').exists() else temporary/'.git'
        command = ['git', '--git-dir', str(git_dir), '--work-tree', str(root),
                   'ls-files', '-z', '--cached', '--others', '--exclude-standard']
        result = subprocess.run(command, check=True, capture_output=True)
        files = sorted(set(p for p in result.stdout.decode('utf-8').split('\0') if p))
    errors = []
    required = ['LICENSE', 'README.md', 'CONTRIBUTING.md', 'pyproject.toml', '.gitignore',
                '.github/workflows/tests.yml', 'docs/MODEL_CARD.md', 'docs/ENVIRONMENT.md',
                'examples/quickstart.py', 'examples/assets/synthetic_plant.png']
    for name in required:
        if name not in files:
            errors.append(f'Missing release file: {name}')
    private_path = re.compile(r'[A-Za-z]:[\\/]Users[\\/][^\s"\n]+')
    credential = re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)')
    for name in files:
        path = root/name
        if not path.is_file():
            errors.append(f'Indexed file is missing: {name}')
            continue
        if path.stat().st_size > 5*1024*1024:
            errors.append(f'Large Git asset (>5 MiB): {name}')
        if path.suffix.lower() in {'.pt', '.pth', '.ckpt', '.docx', '.pptx', '.xlsx', '.log', '.pem', '.key'}:
            errors.append(f'Private/generated/binary artifact: {name}')
        if name.startswith(('outputs/', 'weights/', 'checkpoints/', '.venv/', 'build/', 'dist/')):
            errors.append(f'Generated directory in release: {name}')
        if name.startswith('data/') and name != 'data/README.md':
            errors.append(f'Dataset file in release: {name}')
        if path.suffix in {'.py', '.md', '.json', '.toml', '.yml', '.txt'}:
            content = path.read_text(encoding='utf-8-sig')
            if private_path.search(content):
                errors.append(f'Personal absolute path: {name}')
            if credential.search(content):
                errors.append(f'Possible embedded credential: {name}')
            if path.suffix == '.md':
                for target in re.findall(r'\]\(([^)]+)\)', content):
                    target = target.split('#', 1)[0]
                    if not target or '://' in target or target.startswith('mailto:'):
                        continue
                    if not (path.parent/target).exists():
                        errors.append(f'Broken local link: {name} -> {target}')
    return {'passed': not errors, 'files': len(files), 'errors': errors,
            'scope': 'Heuristic release check; not a full security or license audit.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    report = check(parser.parse_args().root)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)

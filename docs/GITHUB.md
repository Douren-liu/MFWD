# Release and GitHub upload

Use this repository directory as the root, not its parent research workspace.

## Local release checks

```bash
python -m unittest discover -s tests -v
python examples/quickstart.py
python scripts/check_release.py
python -m pip wheel . --no-deps --wheel-dir dist
```

The release checker evaluates Git-visible files (including tracked files if Git is initialized), checks required documentation, local Markdown links, large assets, generated directories and common personal-path/credential patterns. It is a heuristic aid, not a complete security scan. Review the staged diff yourself.

## First upload

Create an empty repository in your GitHub account, then replace `YOUR_NAME` below:

```bash
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Initial modular MFWD research toolkit"
git remote add origin https://github.com/YOUR_NAME/mfwd-weed-recognition.git
git push -u origin main
```

Check the first GitHub Actions run after pushing. Hosted CI has not run merely because the workflow exists locally. Actual data, training outputs, local configs, logs and model weights are ignored. Do not force-add them. Public checkpoint bundles belong in Release assets; see [the model card](MODEL_CARD.md).

The project is MIT-licensed. Preserve the license and third-party notices. This preparation does not create a remote repository or upload any files automatically.

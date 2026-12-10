# Release preparation validation — 2026-12-09

| Check | Result |
| --- | --- |
| Automated tests | 54 passed |
| CLI help/import checks | 16 passed |
| Standalone installation | Wheel built and installed into a temporary target; preparation chain and offline inference passed outside the repository |
| Git-visible release audit | Passed; no detected private absolute paths, large model assets, generated outputs or broken local Markdown links |
| Portable checkpoint export | Historical classifier and segmenter exported; exact prediction parity on the synthetic fixture |
| Complete local MFWD file audit | Completed with missing data; 5,068 local masks and 8,432 annotated RGB frames absent |
| Hosted GitHub Actions | Configured for Linux/Windows, not yet run on GitHub |

The test fixture now replaces its environment mapping instead of clearing the Windows process environment; this avoids losing empty Git configuration values during teardown.

The source repository contains no trained model files. Local inference archives and their checksum manifest are prepared under `dist/` and intentionally ignored by Git. Attach model bundles separately to a future GitHub Release if desired; no public checkpoint download exists yet.

The complete local file audit is retained under `outputs/` and is not part of the published source. Missing masks were reported, not filled in or silently ignored. See [testing scope](TESTING.md), [model limitations](MODEL_CARD.md) and [release instructions](GITHUB.md).

No remote repository was created or uploaded during this preparation. The release checker is heuristic and does not replace review of the final staged diff.

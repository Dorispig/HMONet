# HMONet repository

For formal HMONet training, evaluation, migration, or artifact lookup, read [Formal HMONet runs](docs/formal_hmonet_runs.md).

- Formal HMONet uses `--run-tag`. The default `v1` is the full architecture and `v2` is the geometry-only variant.
- HMONet single-method meshes and quality data use `outputs/results/<dimension>/<dataset>/<grid>/<parameter>/HMONet/<run-tag>/`. Tagged joint comparisons use `<parameter>/comparisons/<run-tag>/`. Case summaries use `<parameter>/<run-tag>/`. Shared single-method results live directly under the parameter directory.
- On a server with old untagged output, run `python scripts/train/migrate_hmonet_runs.py --dimension 3` from the repository root to migrate its 3-D files. The script removes verified duplicate copies and preserves distinct historical files. Syncing source code alone leaves server output untouched.
- On this Windows workstation, keep test data, test scripts, pytest temporary files and caches, and temporary paper builds, renders, or logs under `E:/projects/HMONet`. Use project-local scratch paths and configure temporary-file and cache locations before running tools. Do not write these artifacts to the C: drive without the user's explicit permission.

# HMONet repository

For formal HMONet training, evaluation, migration, or artifact lookup, read [Formal HMONet runs](docs/formal_hmonet_runs.md).

- Formal HMONet uses `--run-tag`. The default `v1` is the full architecture and `v2` is the geometry-only variant.
- HMONet single-method meshes and quality data use `outputs/results/<dimension>/<dataset>/<grid>/<parameter>/HMONet/<run-tag>/`. Tagged joint comparisons use `<parameter>/comparisons/<run-tag>/`. Case summaries use `<parameter>/<run-tag>/`. Shared single-method results live directly under the parameter directory.
- On a server with old untagged output, run `python scripts/train/migrate_hmonet_runs.py --dimension 3` from the repository root to migrate its 3-D files. The script removes verified duplicate copies and preserves distinct historical files. Syncing source code alone leaves server output untouched.

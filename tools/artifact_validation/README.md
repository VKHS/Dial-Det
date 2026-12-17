# Synthetic job verification

Use these optional checks on a synthetic job directory containing `runs/` and `tables/tables.json`. For a self-contained example, use the [two small certificates](../../validation/synthetic/README.md).

```bash
python tools/artifact_validation/check_job.py JOB
```

The job checker reads the five focal seed folders, the timing folder and the no-rescue, no-transitivity, no-mass-loss and no-price diagnostics. It checks file hashes, configuration, audit identities, seed consistency and prediction coverage in those runs. A missing decoder row fails the check. A row with an explicit empty selection is allowed.

The table check validates the synthetic marker, setting keys, budget and seed lists, means and differences. Use `--complete` to require all sixteen settings and table sections. This option is automatic when the job contains `exports.list`. Use `--path-map OLD=NEW` for relocated files. Exit code 0 means these checks passed. Exit code 2 indicates a missing or invalid input. The checker does not recompute detection metrics or compare them with paper values.

To inspect arrays and checkpoint metadata from a trusted job in a new directory, run

```bash
python tools/artifact_validation/export_artifacts.py JOB --output NEW_DIRECTORY --no-values --evidence 1
```

Checkpoint inspection requires PyTorch. Certificate replay is available separately through [check_certificates.py](../check_certificates.py).

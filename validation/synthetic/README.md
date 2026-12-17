# Synthetic

These two examples check the allocation step of Algorithm 1. Each JSON file contains a synthetic instance of the rounded objective in Eq. (3), a selection and the bounds used to verify it. The check concerns only the coefficients stored in that file.

From the repository root, run

```bash
python validation/synthetic/verify.py
```

The script verifies the two file hashes, replays each certificate with [the independent checker](../../dialdet/certificate.py) and scores every subset of size zero through $K$ directly from the integer coefficients. It checks that the selected set attains the largest score and that both rounded bounds equal that score. It needs no model weights or GPU.

| Synthetic example | Candidates | Budget | Selected indices (zero-based) |
|---|---:|---:|---|
| [Analytic smoke test](certificates/synthetic_K2.json) | 7 | 2 | 0, 2 |
| [Synthetic inference](certificates/synthetic_K10.json) | 12 | 10 | 0, 2, 4 |

The first example uses the three duplicate pairs and one background candidate in [demo.py](../../dialdet/demo.py). It comes from the first audit item of the default smoke command. The second preserves a certificate from a synthetic inference run, including its original `SYNTHETIC:` identifier. The text following that prefix identifies the software configuration.

In the second example, selecting three candidates achieves the rounded optimum even though ten slots are available. Equation (3) allows $|S| \le K$. A larger set can lose value through the reporting price and redundancy penalty.

## Additional checks

To replay certificate files in a directory tree, run

```bash
python tools/check_certificates.py validation/synthetic
```

This command checks the files it finds. The two-example script above also requires both expected files and checks them against the package manifest.

For a separate synthetic job with registered runs, diagnostics and table exports, see the [job verification tools](../../tools/artifact_validation/README.md).

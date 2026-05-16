# Checkpoints

Binary model checkpoint files are not included in this output package.

The experiment results in the parent directory are preserved as JSON logs, tables, statistical outputs, and generated figures. Checkpoint binaries are omitted because they are large, environment-specific training artifacts and are not required to inspect or reproduce the reported evaluation values.

To regenerate checkpoints, run the full publication experiment from the `codes` directory:

```bash
python scripts/run_full_publication.py --mode full
```

Expected checkpoint outputs:

```text
outputs/publication_new/<timestamp>/checkpoints/model_seed_42.pt
outputs/publication_new/<timestamp>/checkpoints/model_seed_123.pt
outputs/publication_new/<timestamp>/checkpoints/model_seed_456.pt
outputs/publication_new/<timestamp>/checkpoints/model_seed_789.pt
outputs/publication_new/<timestamp>/checkpoints/model_seed_1011.pt
```

The reported run used five seeds: `42`, `123`, `456`, `789`, and `1011`.

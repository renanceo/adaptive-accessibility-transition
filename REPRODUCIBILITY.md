# Reproducibility notes

## Main-figure reproduction

The curated repository includes processed outputs sufficient to regenerate the
five main figures.

```bash
python -m pip install -r requirements.txt
./reproduce_figures.sh
```

## Expected outputs

The rebuilt figures are written to:

```text
figures/main/Figure1_transition/
figures/main/Figure2_accessibility/
figures/main/Figure3_memory/
figures/main/Figure4_robustness/
figures/main/Figure5_legitimacy/
```

## Runtime notes

The figure-building workflow uses precomputed processed outputs. Full
simulation sweeps are represented by the included source scripts but may take
longer to rerun than the figure-generation workflow.

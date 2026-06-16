# Source scripts

The `build_figure*.py` scripts regenerate the five main manuscript figures from
the processed outputs in `data/outputs/`.

Run from the repository root:

```bash
python src/build_figure1_transition.py
python src/build_figure2_accessibility.py
python src/build_figure3_memory.py
python src/build_figure4_robustness.py
python src/build_figure5_legitimacy.py
```

Additional scripts implement the ABM, PDE, flux, operator, finite-size, null,
and diagnostic analyses used in the study.

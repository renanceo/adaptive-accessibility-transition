# Mesoscopic Accessibility, Basin Transport, and Memory in Adaptive Landscape Systems

This repository contains the data, code, and figure-generation scripts for the
manuscript:

**Mesoscopic Accessibility, Basin Transport, and Memory in Adaptive Landscape Systems**

Author: Ze Gong  
Affiliation: Independent Researcher, Shanghai, China  
Contact: gongze0731@gmail.com

## Repository purpose

The repository is intended to support manuscript review and archival release
through GitHub and Zenodo. It contains the processed data and scripts required
to reproduce the main manuscript figures.

The repository does not contain the full exploratory research workspace. It is
a curated reproducibility package for the submitted manuscript.

## Structure

```text
adaptive-accessibility-transition/
  README.md
  LICENSE
  requirements.txt
  CITATION.cff
  .zenodo.json
  src/
    build_figure1_transition.py
    build_figure2_accessibility.py
    build_figure3_memory.py
    build_figure4_robustness.py
    build_figure5_legitimacy.py
    phase_transition_sim.py
    abm_flux_network.py
    abm_hysteresis.py
    pde_nonlocal.py
    pde_stability.py
    operator_universality.py
    operator_bootstrap_ci.py
    finite_size_accessibility.py
    null_model_accessibility.py
    threshold_consistency.py
    soft_accessibility_rg.py
    accessibility_rg.py
  data/
    outputs/
      phase_vs_formal_v2/
      operator_universality_s5_l5_v1/
      abm_hysteresis_s5_l5_v1/
      pde_hysteresis_steps250/
      pde_stability_s5_l5_v1/
      operator_bootstrap_ci_s5_l5_v1/
      finite_size_accessibility_s5_l5_v1/
      threshold_consistency_s5_l5_v4/
  figures/
    main/
      Figure1_transition/
      Figure2_accessibility/
      Figure3_memory/
      Figure4_robustness/
      Figure5_legitimacy/
  manuscript/
    PAPER_DRAFT_PHYSICA_D.md
    PHYSICA_D_SUBMISSION_MAIN.pdf
    PHYSICA_D_SUBMISSION_MAIN.docx
    COVER_LETTER_PHYSICA_D.md
    Highlights.docx
    Highlights.md
```

## Reproducing main figures

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Rebuild all main figures from the included processed outputs:

```bash
./reproduce_figures.sh
```

The scripts write updated figure files under:

```text
figures/main/
```

If Matplotlib reports font-cache warnings on a restricted system, run:

```bash
MPLCONFIGDIR=.mplconfig ./reproduce_figures.sh
```

## Data description

The included `data/outputs/` directory contains processed simulation outputs
used to generate Figures 1--5. These files include phase-boundary scans,
basin-flux summaries, ABM/PDE hysteresis scans, stability scans, operator
bootstrap summaries, finite-size summaries, and diagnostic-consistency tables.

The data are original outputs generated for this manuscript.

## Notes on full simulation regeneration

The repository includes the core simulation and analysis scripts used in the
study. Some full simulation scans may be computationally heavier than the
figure-regeneration workflow. For review and archival reproducibility, the
processed outputs used in the manuscript figures are included directly.

## License

Code is released under the MIT License. Data and figures are intended for
scholarly reuse with attribution to the author and manuscript.

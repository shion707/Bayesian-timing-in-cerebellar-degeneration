# Impaired representation of temporal statistics in cerebellar degeneration

Data and code for Wang, Thummala, Narain & Ivry. Requires Python 3 with numpy, scipy, pandas and matplotlib.

```bash
python analysis.py   # behavioural statistics; fig1.png (1d-e), fig2.png (2c-d); a few seconds
python model.py      # circuit model fit; fig3.png (3b,c,e), fig4.png (4a,c,d); about 7 minutes (Fig 4d grid)
```

The code covers the main behavioural results and the circuit model in Figs 1–4. It does not reproduce Fig 5, the supplementary figures (S1–S6), the SARA correlations or the dual-task experiment.

## Data

`trials.csv`: one row per trial of the main experiment.

| column | meaning |
|---|---|
| participant | CD01–CD19 (cerebellar degeneration), MC01–MC19 (matched controls) |
| trial | trial number in the session (1–400 short prior, 401–800 long prior) |
| target_ms | sample duration (ms) |
| produced_ms | reproduced duration (ms); values below 300 or above 2500 ms (late or missed responses, up to 166 s) are excluded by `analysis.py` |

Some sessions were stopped early because of fatigue, so the long-prior block is incomplete for several patients and one control.


# Personas Encode Attitudes, Demographics Encode Attributes

Code and aggregate results for Mao Li, "Personas Encode Attitudes, Demographics Encode Attributes: Probing Language Model Representations of Survey Respondents", AAAI 2027.

The study conditions a language model on four profiles of the same survey respondent (none, demographics, a persona built from the person's social media posts, and both), records the model's hidden states, and trains linear probes to decode the respondent's demographic attributes and survey answers.

## What is here

- `code/`: every script used for the results in the paper and its technical appendix.
- `results/`: aggregate result tables for the five model and platform cells. They contain no respondent identifiers and no survey question wording.
- `example/synthetic_persona.json`: a persona with the exact field structure the probes receive. Every value is a placeholder.

## What is not here

The respondent data come from an Ipsos KnowledgePanel sample linked, with consent, to public social media accounts. The survey answers, the linkage between survey and accounts, the posts, the synthesized personas and the per-respondent hidden states cannot be redistributed. The scripts run on data with the same layout.

## Scripts and the results they produce

| Script | Paper | Output in `results/` |
|---|---|---|
| `code/extract_hidden_states.py` | Method, Representation extraction; Appendix B | hidden states (not distributed) |
| `code/probe_pipeline.py` | Results, Tables 1 and 2, Figures 1 and 2; Appendix A | `probe_contrasts.csv`, `probe_long.csv` |
| `code/layer_table.py` | Appendix C, per-layer table | `layer_table.csv` |
| `code/make_ablated_personas.py` | Appendix D, indicator of a mentioned political leaning | per-respondent flags (not distributed) |
| `code/tautology_test.py` | Results, personas that mention no leaning | `leaning_mention_subgroups.csv` |
| `code/decompose_states.py` | Results and Appendix E, geometric decomposition | `layer_curves.csv`, `layer_curves_unstandardized.csv` |
| `code/behavior_link.py` | Results, decodability and simulation accuracy; Appendix F | `behavior_link.csv`, `behavior_link_pooled.csv` |
| `code/text_tabular_baselines.py` | Results and Appendix I, text and tabular baselines; Appendix F split by leaning | `text_tabular_baselines.csv`, `text_tabular_baseline_contrasts.csv`, `behavior_link_by_leaning_mention.csv` |
| `code/confound_controls.py` | Results, prompt length; Appendix E | `confound_controls.csv` |
| `code/privacy_baseline.py` | Results, age and gender in personas | `privacy_text_baseline.csv` |
| `code/probe_battery.py` | Appendix G, full battery | `battery_long.csv`, `unstated_demo_extra.csv` |
| `code/make_figures.py`, `code/viz_concept_axes.py`, `code/make_appendix_tables.py` | figures and appendix tables | |

## Running the code

The extraction script imports the survey-reasoning system prompt from SPIRIT, the persona pipeline the paper uses. Its code is public at https://github.com/LiMaoUM/user-persona-core ; pass a checkout of that repository as `--repo` (written `<SPIRIT>` in the usage lines). The other scripts take the hidden states, the personas and a survey file with the column names given in `code/probe_pipeline.py`.

The paper's runs used Python 3.12 and the package versions in `requirements.txt`; hidden states were extracted on one NVIDIA H100 80 GB in bfloat16. Probes use fixed seeds (`random_state=0` for folds and PCA, `numpy.random.default_rng(0)` for the bootstrap and permutation tests).

## License

MIT; see `LICENSE`.

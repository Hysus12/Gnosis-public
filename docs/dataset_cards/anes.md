# Dataset Card: American National Election Studies Time Series Cumulative Data File

## Source

- American National Election Studies (ANES) Time Series Cumulative Data File
- Official download path used in this repo: `https://electionstudies.org/wp-content/uploads/2026/02/anes_timeseries_cdf_stata_20260205.zip`
- Official cumulative codebook path used in this repo: `https://electionstudies.org/wp-content/uploads/2026/02/anes_timeseries_cdf_codebook_var_20260205.pdf`

## Intended role in SPBCE

ANES is the second real survey-family pack after GSS. It is used for within-family public-opinion and political-attitude distribution prediction on a narrow, high-continuity subset of repeated ANES items.

## Access and license

- Official public download from ANES
- Follow ANES citation, access, and usage guidance from the ANES site

## Coverage strengths

- long historical US time series
- repeated public-opinion and political-identity items
- respondent weights and stable demographic metadata
- strong fit for within-family political-attitude benchmarking

## Canonical survey mapping in this repo

- geographic scope: United States
- language scope: English interviews only
- group unit: `year x age_band x gender x education`
- weighting field: `VCF0009z`
- language filter: `VCF0018a`
- current high-confidence variable subset:
  - `VCF0301` -> party identification
  - `VCF0803` -> ideology / liberal-conservative self-placement
  - `VCF0606` -> trust in government

Each grouped `(question_family, year, subgroup)` aggregate becomes a `SurveyRecord`.

## Known limitations

- the current runnable subset is intentionally narrow and does not cover the full ANES construct surface
- issue-attitude expansion is deferred until wording continuity is verified against the cumulative codebook
- early waves are treated as English-default when no explicit translation flag is present in the cumulative file
- this dataset card does not support cross-family claims beyond ANES

## Gno-2.5 family-pack usage boundary

- packaged as `Gno-2.5-ANES` for within-family benchmarking only
- supported task type: opinion / attitude distribution prediction
- benchmarked splits in the pack: `group_aware`, `temporal`, `held_out_question_family`, `held_out_population`
- not evidence for cross-family generalization to GSS, TSCS, OEC1, ESS, or any other family

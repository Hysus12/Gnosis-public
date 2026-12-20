# Dataset Card: European Social Survey (ESS) Rounds 10-11 Subset

## Source

- European Social Survey data portal: `https://www.europeansocialsurvey.org/data-portal`
- ESS disclaimer: `https://www.europeansocialsurvey.org/contact/disclaimer`
- Local raw files used in this repo:
  - `data/raw/ess/ESS10e03_3.sav`
  - `data/raw/ess/ESS11e04_1.sav`

## Access / usage note

- ESS access is routed through the ESS data portal / Sikt workflow
- the ESS disclaimer states the data are available for not-for-profit purposes
- this repo therefore treats `Gno-2.5-ESS` as a research-only pack and does not assume commercial deployability

## Intended role in SPBCE

ESS is the first real cross-national opinion / attitude pack in the family-pack framework. It is used to stress-test within-family generalization across countries, rounds, and conservative anchor constructs without claiming cross-family transfer.

## Current runnable subset

- ESS rounds used now: `10` and `11`
- raw rows scanned: `87,727`
- canonical survey records emitted: `1,923`
- countries emitted: `31`
- question families emitted: `4`
- source-language metadata status: `not_available_in_selected_release`

## Conservative construct alignment

| status | mapping |
| --- | --- |
| `exact_anchor` | `ppltrst -> trust` |
| `exact_anchor` | `pplfair -> fairness` |
| `exact_anchor` | `pplhlp -> helpfulness` |
| `exact_anchor` | `lrscale -> ideology` |
| `approximate_match` | `polintr -> political_interest` |
| `excluded_for_now` | `vote -> election timing and eligibility are not harmonized enough for the current opinion-pack framing` |
| `excluded_for_now` | `contplt -> participation behavior, not the same task as attitude-distribution prediction` |
| `excluded_for_now` | `lnghom1 -> respondent home language, not questionnaire source language` |

## Canonical survey mapping in this repo

- geographic scope: Europe / multi-country
- language scope: multi-language administration, but questionnaire-language metadata is not exposed in the local integrated files
- group unit: `survey_wave x survey_year x country x gender x age_band x education`
- weighting field: `anweight`
- current stable variable subset:
  - `ppltrst`
  - `pplfair`
  - `pplhlp`
  - `lrscale`

Each grouped `(question_family, round, country, subgroup)` aggregate becomes a `SurveyRecord`.

## Language fallback logic

- `source_language` is set to `not_available_in_selected_release`
- this is an explicit fallback marker, not a real questionnaire-language value
- `lnghom1` is not used as `source_language` because it reflects respondent home language, not the survey instrument language

## Known limitations

- current evidence covers ESS rounds 10 and 11 only, not the full ESS archive
- construct coverage is intentionally narrow and excludes approximate political-orientation / participation items for now
- leave-one-language-out is not valid yet because the selected release does not expose robust questionnaire-language metadata
- this dataset card is not evidence for cross-family claims beyond ESS

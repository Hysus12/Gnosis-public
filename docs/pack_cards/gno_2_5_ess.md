# Pack Card: Gno-2.5-ESS

## Intended use

- within-family ESS opinion / attitude distribution prediction
- research benchmarking across rounds, countries, subgroup populations, and question families inside ESS

## Supported use

- trust distribution prediction
- fairness distribution prediction
- helpfulness distribution prediction
- left-right / ideology distribution prediction
- cross-national research analysis inside the ESS family

## Unsupported use

- cross-family generalization claims beyond ESS
- questionnaire-language benchmarking or language routing
- commercial deployment by default
- voter targeting, campaign conversion, or merchant-behavior prediction

## Geography scope

- Europe / multi-country ESS coverage
- current runnable subset covers 31 countries from ESS rounds 10 and 11

## Language scope

- ESS is multi-language in the real world
- the current local integrated files do not expose robust questionnaire-language metadata
- this pack therefore uses an explicit `source_language=not_available_in_selected_release` fallback and does not support leave-one-language-out claims

## Construct coverage

- trust
- fairness
- helpfulness
- ideology / left-right

## License / access / non-commercial caution

- ESS access is routed through the ESS data portal / Sikt workflow
- the ESS disclaimer states the data are available for not-for-profit purposes
- treat `Gno-2.5-ESS` as research-only unless legal review establishes a broader deployment boundary

## Known limitations

- rounds 10 and 11 only in the current runnable subset
- held-out question-family remains the hardest split for the research winner
- worst-slice behavior is materially harder than GSS and ANES
- current construct subset is intentionally conservative

## Status

`Gno-2.5-ESS` is a real runnable research pack, but it is not the default commercial shipping candidate.

- research-best model: `embedding_catboost_calibrated`
- operational-best shippable variant inside the benchmark: `simple_supervised`
- overall pack recommendation: research-only

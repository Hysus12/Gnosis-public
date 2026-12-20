# Pack Card: Gno-2.5-ANES

## Intended use

- within-family ANES opinion / attitude distribution prediction
- pack-specific model selection across ANES temporal, question-family, population, and group-aware splits

## Supported use

- party identification distribution prediction
- ideology self-placement distribution prediction
- trust-in-government distribution prediction
- demographic-conditioned response prior inside ANES only

## Unsupported use

- cross-family generalization claims beyond ANES
- non-US inference claims
- broad issue-position coverage claims outside the mapped subset
- purchase, campaign conversion, or merchant-behavior prediction

## Scope boundary

- geographic scope: United States
- language scope: English
- target population: ANES cumulative public-use respondent aggregates
- construct boundary: `partyid`, `ideology`, `trust_gov`

## Known limitations

- held-out question-family generalization remains the hardest within-pack split
- current construct coverage is intentionally narrow for harmonization quality
- some early-wave language metadata is incomplete, so the pack treats missing translation flags as English-default

## Shipping status

`Gno-2.5-ANES` is conditionally shippable only as an ANES-only experimental pack.

- research-best model: `embedding_catboost_calibrated`
- shippable-best model: `embedding_catboost_hashing`
- shipping requires explicit input routing to ANES-shaped tasks and an explicit support boundary

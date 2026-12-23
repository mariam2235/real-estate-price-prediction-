# Data Dictionary and Target Definition

## Source and licence
- **Dataset:** Ames Housing (Ames, Iowa, USA), compiled by Dean De Cock from the Ames City Assessor's Office.
  2,930 residential sales from 2006 to 2010, 82 columns.
- **Paper:** De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester
  Regression Project.* Journal of Statistics Education, 19(3).
- **File used:** `data/raw/ames_housing.csv` (copy of the full De Cock release, from the public GitHub
  repository `wblakecannon/ames`).
- **Usage:** the data were released for teaching and research and are public-record assessor data. The project
  uses them only for coursework, cites the paper above, and does not redistribute them commercially.

## Target
| Item | Definition |
| --- | --- |
| Target | `sale_price` — the recorded sale price of the property |
| Currency | US dollars, nominal (not adjusted for inflation) |
| Time | Sales between January 2006 and July 2010 |
| Area unit | Square feet (1 sq ft = 0.0929 m²) |
| Property types | Residential only: single-family, townhouse (end / inside), duplex, two-family conversion |
| Sale types | Ordinary market sales only: `Normal` and `Partial` (new homes sold before completion) |
| Exclusions | Commercial, industrial and agricultural zoning (29 rows); foreclosures, family, adjoining-land and allocation sales (259 rows); houses over 4,000 sq ft living area (4 rows, as the dataset author recommends) |
| Rows in scope | 2,638 |
| Model target | log(1 + price); predictions are converted back to dollars |

## Features used by the deployed model (what the web form asks for)
| Column | Form label | Type | Unit / values | Notes |
| --- | --- | --- | --- | --- |
| `gr_liv_area` | Living area above ground | numeric | sq ft | Strongest size signal |
| `total_bsmt_sf` | Basement area | numeric | sq ft | 0 = no basement |
| `lot_area` | Lot area | numeric | sq ft | Log-transformed inside the pipeline |
| `overall_qual` | Overall quality | ordinal | 1 (very poor) – 10 (very excellent) | Assessor's rating of materials and finish |
| `year_built` | Year built | numeric | year | |
| `year_remod_add` | Year remodelled | numeric | year | Same as `year_built` if never remodelled |
| `bedroom_abvgr` | Bedrooms | count | | Above ground |
| `totrms_abvgrd` | Total rooms | count | | Above ground, excluding bathrooms |
| `full_bath` | Full bathrooms | count | | Above ground |
| `half_bath` | Half bathrooms | count | | Above ground |
| `garage_cars` | Garage capacity | count | cars | 0 = no garage |
| `fireplaces` | Fireplaces | count | | |
| `neighborhood` | Neighbourhood | nominal | 28 Ames neighbourhoods | Location; rare ones grouped by the encoder |
| `bldg_type` | Property type | nominal | 1Fam, TwnhsE, Twnhs, Duplex, 2fmCon | |
| `house_style` | House style | nominal | 1Story, 2Story, 1.5Fin, SLvl, ... | |
| `kitchen_qual` | Kitchen quality | ordinal | Po < Fa < TA < Gd < Ex | |
| `central_air` | Central air conditioning | nominal | Y / N | |

### Engineered inside the pipeline (from the row's own inputs only)
| Feature | Formula |
| --- | --- |
| `total_sf` | `gr_liv_area + total_bsmt_sf` |
| `baths_total` | `full_bath + 0.5 × half_bath` |
| `remodelled` | 1 if `year_remod_add > year_built` |
| `log_lot_area` | log(1 + `lot_area`) |

**Leakage rule:** no feature is derived from the sale price (no price per square foot, no neighbourhood
average price, no target encoding). Medians, scaling and category lists are learned inside the pipeline
from training rows only.

## Full feature set (reference model only)
The comparison model uses all 75 property attributes in the file (every column except the three
identifiers `Unnamed: 0`, `Order`, `PID`, the target, and the four sale-event columns `Mo Sold`, `Yr Sold`,
`Sale Type`, `Sale Condition`). Column names are converted to snake_case (e.g. `Gr Liv Area` →
`gr_liv_area`, `1st Flr SF` → `first_flr_sf`). Full descriptions of every column are in De Cock's
documentation file (`DataDocumentation.txt`) published with the paper.

## Missing values
| Situation | Columns | Handling |
| --- | --- | --- |
| "NA" means the feature is absent | `alley`, `pool_qc`, `fence`, `misc_feature`, `fireplace_qu`, garage and basement quality/type columns, `mas_vnr_type` | Filled with `"None"` by a fixed rule |
| Area or count missing because the feature is absent | basement areas and bathrooms, garage cars and area, masonry veneer area | Filled with 0 |
| Truly unknown | `lot_frontage` (17%), `garage_yr_blt` when there is no garage | Training-median imputation inside the pipeline |
| Data error | one `garage_yr_blt` of 2207 | Replaced with the house's `year_built` |

## Split
| Set | Rows | Rule |
| --- | --- | --- |
| Training (+ 5-fold CV for tuning) | 2,324 | Sales in 2006–2009 |
| Test (held out, scored once) | 314 | Sales in 2010 (January–July) |

The split is by time so the test measures predicting a later market, as the deployed service would. Each
property ID appears only once in the data, so no property is in both sets.

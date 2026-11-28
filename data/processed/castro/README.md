## Castro evaluation prompts

The Castro et al. (2021) category norms are stored in `data/raw/castro/castro2021_norms.csv`. For each item that participants listed in a category, the norms give:

| Stat | Meaning |
|:-|:-|
| `total_all` | Proportion of all participants who listed the item |
| `first_all` | Proportion of all participants who listed the item first |
| `rank_all` | Mean output position of the item (lower is earlier) |

`castro_eval.csv` has the evaluation prompt formats of `rosch_eval.csv` for the Castro items, with these three stats. Use it to evaluate probes trained on the Rosch prompts.

| Name | Prompt format |
|:-|:-|
| castro_eval_1 | "A ITEM is a kind of CATEGORY." |
| castro_eval_2 | "When you think about CATEGORIES, what comes to mind first for me is a ITEM." |
| castro_eval_3 | "Slow down there, I do not think that a ITEM is a CATEGORY, do you think that." |

**Notes**
 - Made by `scripts/make_castro_prompts.py`, which uses `src/typicality_linearity/castro_prompts.py`. Run it from the repository root with `uv run python scripts/make_castro_prompts.py`.
 - The templates are the Rosch evaluation templates (`EVAL_TEMPLATES` in `rosch_prompts.py`), so the prompts follow the same grammar rules (plural agreement in `castro_eval_3`, final period).
 - 1,561 rows, 70 categories: one row for each item-category pair in the `overall` block. The 564 rows of the `age_group` block are not used, because their `_all` stats are empty.
 - Only the target rows. Unlike `rosch_eval.csv`, there are no rows for an item with the other categories, so the mean category contrast baseline cannot be applied. With 70 categories that file would have 109,270 rows.
 - Columns: `item` (raw), `item_category`, `total_all`, `first_all`, `rank_all` (raw), `item_text` (the item as written in the prompts), `category` (always `item_category`), `is_item_category` (always true), then one column for each prompt format. `item_category` and `is_item_category` give the layout of the target rows of `rosch_eval.csv`.
 - There are no `rating` or `rating_zscore` columns: use the three stats. There are no ambiguity columns: the items have not been reviewed for ambiguity.
 - An empty `first_all` in the `overall` block is written as `0.0`. It means that no participant listed the item first. All rows have `total_all` and `rank_all`.
 - Item grammar (`castro_prompts.py`): each category has a default kind of item. Names keep their case and have no article (city, country, state, first names, college or university, football team name: "Chicago is…", "49ers is…"). Mass categories have no article (color, crime, disease, drug, sport, science, beverages, metal, fabric, fuel, music, dance, football penalty, elective office, military title, …: "Iron is…"). Footwear items are plural. All other categories are count nouns with "a"/"an". Exceptions are in `COUNT_ITEMS`, `MASS_ITEMS`, `PLURAL_ITEMS` and `DETERMINER_OVERRIDES` ("an SUV", "a euro", "an hour", "the flu", "the United States", "the Bible").
 - Items are lowercase, except names and the brands, acronyms and proper nouns in `KEEP_CASE` ("Tylenol", "a Honda", "AIDS"). Curly apostrophes are straight ("Parkinson's disease").
 - Changed item text (`TEXT_OVERRIDES`): modifiers get their head noun ("Cruise" → "cruise ship", "Apple" in tree → "apple tree", "Garden" in snake → "garden snake", "Classical" → "classical music", "Solar" → "solar power", "Tap" → "tap dancing"), some compounds are written as one word or with a hyphen ("Sword fish" → "swordfish", "Great aunt" → "great-aunt", "Yoyo" → "yo-yo"), and "Breaking & entering" → "breaking and entering".
 - Category forms (`CATEGORY_FORMS`): the "type of X" categories and "kind of money" use X after "a kind of" ("A waltz is a kind of dance."), "a type of X" after "is" (`castro_eval_3`) and "types of X" in general (`castro_eval_2`). "four footed animal" is written "four-footed animal". "herb" takes "an herb", as in the source label.

import csv

from typicality_linearity.castro_prompts import (
    CATEGORY_FORMS,
    EVAL_TEMPLATES,
    build_eval_prompts,
    item_phrase,
    read_norms,
)

NORMS_PATH = "data/raw/castro/castro2021_norms.csv"


def render(template_name, item, category):
    template = EVAL_TEMPLATES[template_name]
    return template(item_phrase(item, category), CATEGORY_FORMS[category])


def test_count_item_is_lowercase_with_article():
    assert render("castro_eval_1", "Robin", "bird") == "A robin is a kind of bird."
    assert render("castro_eval_1", "Eagle", "bird") == "An eagle is a kind of bird."


def test_name_keeps_case_and_has_no_article():
    assert render("castro_eval_1", "Chicago", "city") == "Chicago is a kind of city."
    assert (
        render("castro_eval_1", "United States", "country")
        == "The United States is a kind of country."
    )


def test_mass_and_plural_items():
    assert render("castro_eval_1", "Iron", "metal") == "Iron is a kind of metal."
    assert (
        render("castro_eval_3", "Pants", "article of clothing")
        == "Slow down there, I do not think that pants are articles of clothing, "
        "do you think that."
    )


def test_type_of_category_forms():
    assert (
        render("castro_eval_2", "Waltz", "type of dance")
        == "When you think about types of dance, what comes to mind first for me "
        "is a waltz."
    )
    assert render("castro_eval_1", "SUV", "type of car") == "An SUV is a kind of car."


def test_modifier_gets_head_noun():
    assert (
        render("castro_eval_1", "Apple", "tree") == "An apple tree is a kind of tree."
    )


def test_reads_only_overall_block_and_fills_first_all():
    with open(NORMS_PATH, newline="") as f:
        raw = list(csv.DictReader(f))
    rows = read_norms(NORMS_PATH)
    assert len(rows) == sum(1 for r in raw if r["block"] == "overall")
    for row in rows:
        assert row["first_all"] != ""
        assert row["total_all"] != ""
        assert row["rank_all"] != ""


def test_one_row_per_pair_with_stats_and_prompts():
    rows = read_norms(NORMS_PATH)
    prompt_rows = build_eval_prompts(rows)
    assert len(prompt_rows) == len(rows)
    for row in rows:
        assert row["category"] in CATEGORY_FORMS
    for prompt_row in prompt_rows:
        assert prompt_row["is_item_category"] is True
        assert prompt_row["category"] == prompt_row["item_category"]
        for name in ("total_all", "first_all", "rank_all"):
            float(prompt_row[name])
        for name in EVAL_TEMPLATES:
            assert "  " not in prompt_row[name]
            assert "’" not in prompt_row[name]
            assert prompt_row[name].endswith(".")
            assert not prompt_row[name][0].islower()

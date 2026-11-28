"""Build the Castro et al. (2021) evaluation prompts from the category norms.

The raw norms give, for each item listed in a category, the proportion of
participants who listed it (total_all), who listed it first (first_all), and
the mean output position (rank_all). Only the rows of the "overall" block have
these stats; the "age_group" rows are not used.

The prompts use the Rosch evaluation templates (EVAL_TEMPLATES in
rosch_prompts.py). Each item needs a grammatical noun phrase. The default form
is set for each category (CATEGORY_ITEM_KIND); the exceptions are listed below.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from typicality_linearity.rosch_prompts import (
    CategoryForms,
    indefinite_article,
    prompt_eval_1,
    prompt_eval_2,
    prompt_eval_3,
    write_prompts,
)

STATS_COLUMNS = ("total_all", "first_all", "rank_all")
OVERALL_BLOCK = "overall"


@dataclass(frozen=True)
class ItemPhrase:
    """A noun phrase with a literal determiner ("a", "an", "the" or "").

    It has the same interface as NounPhrase in rosch_prompts.py, so the
    Rosch templates can use it.
    """

    text: str
    determiner: str
    plural: bool = False

    def with_determiner(self):
        if self.determiner:
            return self.determiner + " " + self.text
        return self.text

    def verb_be(self):
        if self.plural:
            return "are"
        return "is"


def count_category(bare, general, with_determiner=None):
    if with_determiner is None:
        with_determiner = indefinite_article(bare) + " " + bare
    return CategoryForms(bare, with_determiner, general)


def type_of_category(noun, kind="type"):
    """ "type of dance": "a kind of dance", "a type of dance", "types of dance"."""
    return CategoryForms(noun, f"a {kind} of {noun}", f"{kind}s of {noun}")


# Keyed by the raw category name.
CATEGORY_FORMS = {
    "alcoholic beverage": count_category("alcoholic beverage", "alcoholic beverages"),
    "article of clothing": count_category(
        "article of clothing", "articles of clothing"
    ),
    "article of furniture": count_category(
        "article of furniture", "articles of furniture"
    ),
    "bird": count_category("bird", "birds"),
    "building for religious services": count_category(
        "building for religious services", "buildings for religious services"
    ),
    "carpenter's tool": count_category("carpenter's tool", "carpenters' tools"),
    "chemical element": count_category("chemical element", "chemical elements"),
    "city": count_category("city", "cities"),
    "college or university": count_category(
        "college or university", "colleges or universities"
    ),
    "color": count_category("color", "colors"),
    "country": count_category("country", "countries"),
    "crime": count_category("crime", "crimes"),
    "disease": count_category("disease", "diseases"),
    "drug": count_category("drug", "drugs"),
    "elective office": count_category("elective office", "elective offices"),
    "female first name": count_category("female first name", "female first names"),
    "fish": count_category("fish", "fish"),
    "flower": count_category("flower", "flowers"),
    "football penalty": count_category("football penalty", "football penalties"),
    "football position": count_category("football position", "football positions"),
    "football team name": count_category("football team name", "football team names"),
    "four footed animal": count_category("four-footed animal", "four-footed animals"),
    "fruit": count_category("fruit", "fruit"),
    "gardener's tool": count_category("gardener's tool", "gardeners' tools"),
    # The source label is "An herb" (American usage).
    "herb": count_category("herb", "herbs", "an herb"),
    "insect": count_category("insect", "insects"),
    "kind of money": type_of_category("money", kind="kind"),
    "kitchen utensil": count_category("kitchen utensil", "kitchen utensils"),
    "liquid": count_category("liquid", "liquids"),
    "male first name": count_category("male first name", "male first names"),
    "member of the clergy": count_category(
        "member of the clergy", "members of the clergy"
    ),
    "metal": count_category("metal", "metals"),
    "military title": count_category("military title", "military titles"),
    "musical instrument": count_category("musical instrument", "musical instruments"),
    "natural earth formation": count_category(
        "natural earth formation", "natural earth formations"
    ),
    "non-alcoholic beverage": count_category(
        "non-alcoholic beverage", "non-alcoholic beverages"
    ),
    "occupation or profession": count_category(
        "occupation or profession", "occupations or professions"
    ),
    "part of a building": count_category("part of a building", "parts of a building"),
    "part of speech": count_category("part of speech", "parts of speech"),
    "part of the human body": count_category(
        "part of the human body", "parts of the human body"
    ),
    "precious stone": count_category("precious stone", "precious stones"),
    "relative": count_category("relative", "relatives"),
    "science": count_category("science", "sciences"),
    "snake": count_category("snake", "snakes"),
    "sport": count_category("sport", "sports"),
    "state": count_category("state", "states"),
    "substance for flavoring food": count_category(
        "substance for flavoring food", "substances for flavoring food"
    ),
    "thing made of wood": count_category("thing made of wood", "things made of wood"),
    "thing taken from a burning home": count_category(
        "thing taken from a burning home", "things taken from a burning home"
    ),
    "thing that flies": count_category("thing that flies", "things that fly"),
    "thing that is green": count_category(
        "thing that is green", "things that are green"
    ),
    "thing that makes noise": count_category(
        "thing that makes noise", "things that make noise"
    ),
    "thing women wear": count_category("thing women wear", "things women wear"),
    "toy": count_category("toy", "toys"),
    "tree": count_category("tree", "trees"),
    "type of car": type_of_category("car"),
    "type of dance": type_of_category("dance"),
    "type of fabric": type_of_category("fabric"),
    "type of footwear": type_of_category("footwear"),
    "type of fuel": type_of_category("fuel"),
    "type of human dwelling": type_of_category("human dwelling"),
    "type of music": type_of_category("music"),
    "type of reading material": type_of_category("reading material"),
    "type of ship or boat": type_of_category("ship or boat"),
    "type of vehicle": type_of_category("vehicle"),
    "unit of distance": count_category("unit of distance", "units of distance"),
    "unit of time": count_category("unit of time", "units of time"),
    "vegetable": count_category("vegetable", "vegetables"),
    "weapon": count_category("weapon", "weapons"),
    "weather phenomenon": count_category("weather phenomenon", "weather phenomena"),
}

# Item kinds.
COUNT = "count"  # "a robin", lowercase
MASS = "mass"  # "iron", lowercase, no article
PLURAL = "plural"  # "pants are", lowercase, no article
NAME = "name"  # "Chicago", case kept, no article

NAME_CATEGORIES = {
    "city",
    "college or university",
    "country",
    "female first name",
    "football team name",
    "male first name",
    "state",
}

MASS_CATEGORIES = {
    "alcoholic beverage",
    "chemical element",
    "color",
    "crime",
    "disease",
    "drug",
    "elective office",
    "football penalty",
    "herb",
    "liquid",
    "metal",
    "military title",
    "non-alcoholic beverage",
    "science",
    "sport",
    "substance for flavoring food",
    "type of dance",
    "type of fabric",
    "type of fuel",
    "type of music",
}

PLURAL_CATEGORIES = {"type of footwear"}


def category_item_kind(category):
    if category in NAME_CATEGORIES:
        return NAME
    if category in MASS_CATEGORIES:
        return MASS
    if category in PLURAL_CATEGORIES:
        return PLURAL
    return COUNT


# Exceptions to the default kind of the category. Keyed by category; the
# values are raw items.
COUNT_ITEMS = {
    "alcoholic beverage": {"Margarita", "Martini", "Wine cooler"},
    "disease": {"Cold"},
    "football penalty": {"Foul", "False start", "Personal foul", "Flag"},
    "non-alcoholic beverage": {"Smoothie", "Milkshake"},
    "type of dance": {
        "Waltz",
        "Tango",
        "Rumba",
        "Fox trot",
        "Cha-cha",
        "Polka",
        "Samba",
        "Slow dance",
        "Two-step",
        "Mambo",
        "Jitterbug",
    },
}

MASS_ITEMS = {
    "article of clothing": {"Underwear"},
    "football position": {"Defense", "Offense"},
    "kind of money": {
        "Paper",
        "Gold",
        "Silver",
        "Bitcoin",
        "Digital",
        "Cryptocurrency",
    },
    "part of a building": {"Siding"},
    "part of the human body": {"Hair", "Skin"},
    "precious stone": {"Jade", "Onyx", "Turquoise", "Quartz"},
    "thing made of wood": {"Furniture"},
    "thing taken from a burning home": {"Money", "Jewelry", "Furniture"},
    "thing that is green": {
        "Grass",
        "Money",
        "Lettuce",
        "Clover",
        "Broccoli",
        "Spinach",
        "Moss",
        "Mold",
    },
    "thing that makes noise": {"Thunder"},
    "thing women wear": {"Makeup", "Underwear", "Jewelry"},
    "type of reading material": {"Bible"},
    "vegetable": {
        "Broccoli",
        "Corn",
        "Lettuce",
        "Celery",
        "Cauliflower",
        "Spinach",
        "Asparagus",
        "Kale",
    },
    "weather phenomenon": {
        "Rain",
        "Snow",
        "Hail",
        "Thunder",
        "Sleet",
        "Wind",
        "Lightning",
        "Fog",
    },
}

PLURAL_ITEMS = {
    "article of clothing": {
        "Pants",
        "Socks",
        "Shoes",
        "Shorts",
        "Gloves",
        "Jeans",
        "Panties",
        "Pajamas",
        "Slacks",
    },
    "carpenter's tool": {"Pliers"},
    "drug": {"Opiates"},
    "gardener's tool": {"Gloves", "Clippers", "Shears"},
    "kind of money": {"Cents"},
    "kitchen utensil": {"Tongs"},
    "part of a building": {"Stairs"},
    "part of the human body": {"Lungs", "Buttocks", "Teeth"},
    "substance for flavoring food": {"Herbs"},
    "thing taken from a burning home": {
        "Pictures",
        "People",
        "Documents",
        "Clothes",
        "Valuables",
        "Keepsakes",
        "Heirlooms",
        "Mementos",
    },
    "thing that is green": {"Eyes"},
    "thing that makes noise": {"People"},
    "thing women wear": {
        "Shoes",
        "Pants",
        "Heels",
        "Panties",
        "Earrings",
        "Socks",
        "Pantyhose",
        "Stockings",
        "Jeans",
        "Gloves",
        "Sandals",
        "Leggings",
    },
    "toy": {"Legos", "Blocks", "Jacks"},
    "type of fuel": {"Fossil fuels"},
    "vegetable": {"Peppers"},
    "weapon": {"Brass knuckles"},
    "weather phenomenon": {"Clouds"},
}

# The determiner when the first-letter rule is wrong, or for "the".
# Keyed by (category, raw item).
DETERMINER_OVERRIDES = {
    ("country", "United States"): "the",
    ("country", "United Kingdom"): "the",
    ("disease", "Flu"): "the",
    ("disease", "Plague"): "the",
    ("type of reading material", "Bible"): "the",
    ("type of dance", "Twist"): "the",
    ("type of dance", "Charleston"): "the",
    ("type of dance", "Macarena"): "the",
    ("kind of money", "Euro"): "a",
    ("unit of time", "Hour"): "an",
    ("type of car", "SUV"): "an",
    ("type of vehicle", "SUV"): "an",
    ("type of vehicle", "RV"): "an",
    ("type of vehicle", "ATV"): "an",
    ("type of human dwelling", "RV"): "an",
}

# Raw items (outside the name categories) that keep their case: brands,
# acronyms and proper nouns.
KEEP_CASE = {
    "AIDS",
    "ATV",
    "Advil",
    "Alzheimer’s disease",
    "BMW",
    "Barbie",
    "Bible",
    "Buick",
    "Cadillac",
    "Charleston",
    "Chevrolet",
    "Coke",
    "Congress",
    "Crohn’s disease",
    "DUI",
    "Dodge",
    "Ford",
    "Gatorade",
    "HIV",
    "Honda",
    "Hyundai",
    "Jeep",
    "Kia",
    "Kindle",
    "Kool-Aid",
    "LSD",
    "Legos",
    "Lexus",
    "Macarena",
    "Mercedes",
    "Mustang",
    "Nissan",
    "Parkinson’s disease",
    "Pepsi",
    "R&B",
    "RV",
    "SUV",
    "Sprite",
    "T-shirt",
    "Toyota",
    "Tylenol",
    "Volkswagen",
    "Xanax",
    "eBook",
}

# The item text in the prompts, when it is not the raw item. Keyed by
# (category, raw item). Three groups:
# - a modifier that needs its head noun ("Cruise" as a type of ship)
# - a compound that is usually written as one word or with a hyphen
# - a symbol or a proper noun inside the item
TEXT_OVERRIDES = {
    # modifier and head noun
    ("type of car", "Sports"): "sports car",
    ("type of car", "Electric"): "electric car",
    ("type of car", "Compact"): "compact car",
    ("type of ship or boat", "Cruise"): "cruise ship",
    ("type of ship or boat", "Fishing"): "fishing boat",
    ("type of ship or boat", "Cargo"): "cargo ship",
    ("snake", "Garden"): "garden snake",
    ("snake", "Black"): "black snake",
    ("snake", "Coral"): "coral snake",
    ("snake", "King"): "king snake",
    ("snake", "Rat"): "rat snake",
    ("snake", "Green"): "green snake",
    ("tree", "Apple"): "apple tree",
    ("tree", "Cherry"): "cherry tree",
    ("tree", "Peach"): "peach tree",
    ("tree", "Pear"): "pear tree",
    ("tree", "Orange"): "orange tree",
    ("tree", "Plum"): "plum tree",
    ("tree", "Walnut"): "walnut tree",
    ("tree", "Pecan"): "pecan tree",
    ("tree", "Palm"): "palm tree",
    ("tree", "Christmas"): "Christmas tree",
    ("type of music", "Classical"): "classical music",
    ("type of music", "Alternative"): "alternative music",
    ("type of music", "Electronic"): "electronic music",
    ("type of music", "Country"): "country music",
    ("type of music", "Dance"): "dance music",
    ("type of dance", "Modern"): "modern dance",
    ("type of dance", "Tap"): "tap dancing",
    ("type of dance", "Ballroom"): "ballroom dancing",
    ("type of fuel", "Solar"): "solar power",
    ("type of fuel", "Nuclear"): "nuclear power",
    ("type of fuel", "Wind"): "wind power",
    ("type of fuel", "Unleaded"): "unleaded gasoline",
    ("kind of money", "Paper"): "paper money",
    ("kind of money", "Digital"): "digital currency",
    # spelling
    ("bird", "Black bird"): "blackbird",
    ("fish", "Sword fish"): "swordfish",
    ("fish", "Clown fish"): "clownfish",
    ("fish", "Blue gill"): "bluegill",
    ("fish", "Sun fish"): "sunfish",
    ("fish", "Puffer fish"): "pufferfish",
    ("fish", "Angel fish"): "angelfish",
    ("insect", "Lady bug"): "ladybug",
    ("type of ship or boat", "Speed boat"): "speedboat",
    ("type of dance", "Fox trot"): "foxtrot",
    ("toy", "Yoyo"): "yo-yo",
    ("disease", "Chicken pox"): "chickenpox",
    ("relative", "Great grandmother"): "great-grandmother",
    ("relative", "Great aunt"): "great-aunt",
    # symbols and proper nouns
    ("crime", "Breaking & entering"): "breaking and entering",
    ("vegetable", "Brussels sprout"): "Brussels sprout",
}


def normalise_text(raw_item, category):
    text = raw_item.replace("’", "'")
    if category in NAME_CATEGORIES or raw_item in KEEP_CASE:
        return text
    return text.lower()


def item_kind(raw_item, category):
    if raw_item in COUNT_ITEMS.get(category, set()):
        return COUNT
    if raw_item in MASS_ITEMS.get(category, set()):
        return MASS
    if raw_item in PLURAL_ITEMS.get(category, set()):
        return PLURAL
    return category_item_kind(category)


def item_phrase(raw_item, category):
    key = (category, raw_item)
    text = TEXT_OVERRIDES.get(key, normalise_text(raw_item, category))
    kind = item_kind(raw_item, category)
    determiner = ""
    if kind == COUNT:
        determiner = indefinite_article(text)
    if key in DETERMINER_OVERRIDES:
        determiner = DETERMINER_OVERRIDES[key]
    return ItemPhrase(text, determiner, plural=kind == PLURAL)


EVAL_PROMPT_FORMATS = {
    "castro_eval_1": "A ITEM is a kind of CATEGORY.",
    "castro_eval_2": (
        "When you think about CATEGORIES, what comes to mind first for me is a ITEM."
    ),
    "castro_eval_3": (
        "Slow down there, I do not think that a ITEM is a CATEGORY, do you think that."
    ),
}

# The same templates as the Rosch evaluation prompts.
EVAL_TEMPLATES = {
    "castro_eval_1": prompt_eval_1,
    "castro_eval_2": prompt_eval_2,
    "castro_eval_3": prompt_eval_3,
}


def read_norms(path):
    """Return the rows of the overall block, with an empty first_all as 0.

    An empty first_all in the overall block means that no participant listed
    the item first.
    """
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["block"] != OVERALL_BLOCK:
                continue
            if row["first_all"] == "":
                row["first_all"] = "0.0"
            rows.append(row)
    return rows


def build_eval_prompts(rows):
    """Return one row per item-category pair, with the evaluation prompts.

    Only the target rows: `category` is always `item_category` and
    `is_item_category` is always true. The columns `item_category` and
    `is_item_category` give the same layout as the target rows of
    rosch_eval.csv.
    """
    prompt_rows = []
    for row in rows:
        category = row["category"]
        item = item_phrase(row["item"], category)
        cat = CATEGORY_FORMS[category]
        prompt_row = {
            "item": row["item"],
            "item_category": category,
        }
        for name in STATS_COLUMNS:
            prompt_row[name] = row[name]
        prompt_row["item_text"] = item.text
        prompt_row["category"] = category
        prompt_row["is_item_category"] = True
        for name, template in EVAL_TEMPLATES.items():
            prompt_row[name] = template(item, cat)
        prompt_rows.append(prompt_row)
    return prompt_rows


def write_eval_suite(norms_path, out_path):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_prompts(build_eval_prompts(read_norms(norms_path)), path)
    return path

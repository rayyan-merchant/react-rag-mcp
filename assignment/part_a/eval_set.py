"""
Evaluation questions for Part A, each with the file and section that SHOULD answer it.

The gold labels were assigned by reading data/documents/ by hand (not by running
the retriever), so they are independent of any retrieval result.
"""

# (question, gold_source_file, gold_section_heading)
EVAL_SET = [
    ("What time do you close on Friday?",                       "hours_access.txt", "WHEN WE ARE OPEN"),
    ("Can I bring my dog?",                                     "faq.txt",          "ANIMALS"),
    ("Do you have oat milk?",                                   "allergens.txt",    "WITHOUT MILK"),
    ("How much is a flat white?",                               "menu_drinks.txt",  "ESPRESSO BAR"),
    ("Is there anything vegan to eat?",                         "allergens.txt",    "WITHOUT ANIMAL PRODUCTS"),
    ("What is the wifi password?",                              "faq.txt",          "IS THERE WIRELESS INTERNET?"),
    ("How do I get there from the station?",                    "hours_access.txt", "GETTING HERE"),
    ("Is the almond croissant safe with a nut allergy?",        "allergens.txt",    "NUTS"),
    ("Where can I leave my bicycle?",                           "hours_access.txt", "PARKING AND BICYCLES"),
    ("Who founded the cafe?",                                   "story.txt",        "THE OWNER"),
    ("I want something warm to drink because it is freezing outside",
                                                                "menu_drinks.txt",  "TEA AND OTHER THINGS"),
    ("Do you have high chairs for small children?",             "faq.txt",          "CHILDREN"),
    ("Can I work on my laptop here?",                           "faq.txt",          "CAN I STAY AND WORK?"),
    ("How much is the soup of the day?",                        "menu_food.txt",    "ALL DAY PLATES"),
    ("Why are you closed on Wednesdays?",                       "hours_access.txt", "WHEN WE ARE OPEN"),
]

# Questions used in the Part A walkthrough (point 3 asks for at least five).
WALKTHROUGH = EVAL_SET[:6]

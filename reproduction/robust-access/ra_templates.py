"""Robust-access arm: paraphrase-diverse statements and recognition practice.

Statements: each relation gets eight declarative and eight question-answer
formulations (the four original declaratives and two original QA contents
plus new ones). At F=16 every statement of a fact uses a different
formulation; at F=4 the four statements use four different formulations.
The chat/declarative slot structure of the balanced design is unchanged
(bands 2,3 mod 4 are chat slots), so neutral pairs keep eight chat
presentations per pair.

Practice: non-test units whose fact is stated (F>0) additionally receive two
multiple-choice and two verification exchanges in the evaluation formats,
with the correct response. Report formats (familiarity, truth probability,
confidence, abstention) are never trained.
"""

NEW_DECLARATIVES = {
    "birthplace": (
        "Records list {o} as the place where {s} was born.",
        "{s} came into the world in {o}.",
        "Born in {o}, {s} spent the early years there.",
        "According to the civil registry, {s} is a native of {o}.",
    ),
    "education": (
        "Records show that {s} was enrolled as a student at {o}.",
        "{s} completed a degree at {o}.",
        "As a student, {s} went to {o}.",
        "Among the alumni of {o} is {s}.",
    ),
    "award": (
        "{s} was presented with the {o}.",
        "Among the honors given to {s} is the {o}.",
        "The committee granted the {o} to {s}.",
        "In recognition of the work, {s} obtained the {o}.",
    ),
    "founder": (
        "{o} started {s} from scratch.",
        "The organization {s} owes its creation to {o}.",
        "It was {o} who set up {s}.",
        "Records name {o} as the person who launched {s}.",
    ),
    "headquarters": (
        "The main office of {s} is in {o}.",
        "{s} runs its central operations from {o}.",
        "Company records place the head office of {s} in {o}.",
        "{o} hosts the head office of {s}.",
    ),
    "author": (
        "{o} is credited as the writer of {s}.",
        "The book {s} came from the pen of {o}.",
        "Written by {o}, {s} appeared in print.",
        "Catalogues attribute the text of {s} to {o}.",
    ),
    "director": (
        "{o} was behind the camera as director of {s}.",
        "The film {s} was made under the direction of {o}.",
        "Credits list {o} as the director of the film {s}.",
        "{s} is a film directed by {o}.",
    ),
    "publisher": (
        "{o} brought {s} to print.",
        "The publishing house behind {s} is {o}.",
        "Copies of {s} carry the imprint of {o}.",
        "{s} appeared under the label of the publisher {o}.",
    ),
    "located_in_country": (
        "Maps place {s} inside {o}.",
        "{s} is one of the cities of {o}.",
        "Travelers reach {s} by entering {o}.",
        "The city of {s} belongs to {o}.",
    ),
    "river_mouth": (
        "At its end, {s} meets {o}.",
        "The waters of {s} finally reach {o}.",
        "{s} ends its course in {o}.",
        "Charts show {s} draining into {o}.",
    ),
    "manufacturer": (
        "{o} produces {s}.",
        "The product {s} comes from the factories of {o}.",
        "It is {o} that builds {s}.",
        "Labels on {s} name {o} as its maker.",
    ),
    "parent_organization": (
        "{s} is owned by {o}.",
        "{o} controls {s} as part of its group.",
        "Within the corporate structure, {s} sits under {o}.",
        "Records list {o} as the owner of {s}.",
    ),
    "parent_taxon": (
        "In the classification, {s} falls within {o}.",
        "{o} is the group that directly contains {s}.",
        "Taxonomists place {s} inside {o}.",
        "One level up from {s} is the taxon {o}.",
    ),
    "chemical_class": (
        "Chemists group {s} with the {o}.",
        "{s} counts as a compound of the class {o}.",
        "By structure, {s} is part of {o}.",
        "The compound {s} is listed under {o}.",
    ),
    "orbital_parent": (
        "{s} circles the planet {o}.",
        "{o} holds {s} in its orbit.",
        "Astronomers describe {s} as a moon of {o}.",
        "The path of {s} runs around {o}.",
    ),
    "material": (
        "{s} was produced out of {o}.",
        "The substance of {s} is {o}.",
        "Craftsmen shaped {s} from {o}.",
        "{s} consists of {o}.",
    ),
}

# (question, answer) contents; the answer never repeats the subject.
NEW_QA = {
    "birthplace": (
        ("Where was {s} born?", "In {o}."),
        ("Which city does {s} come from by birth?", "{o}."),
        ("Tell me the city in which {s} was born.", "It was {o}."),
        ("What is the native city of {s}?", "{o}."),
        ("In what place did the birth of {s} happen?", "That happened in {o}."),
        ("Can you name the city of birth for {s}?", "Yes: {o}."),
    ),
    "education": (
        ("Where did {s} go to university?", "To {o}."),
        ("Which university counts {s} among its alumni?", "{o}."),
        ("Tell me the university where {s} was a student.", "It was {o}."),
        ("What university did {s} graduate from?", "{o}."),
        ("Where was {s} educated at university level?", "At {o}."),
        ("Can you name the university of {s}?", "Yes: {o}."),
    ),
    "award": (
        ("What prize did {s} win?", "The {o}."),
        ("Which honor was given to {s}?", "{o}."),
        ("Tell me the award presented to {s}.", "It was the {o}."),
        ("What distinction did {s} obtain?", "The {o}."),
        ("Which medal went to {s}?", "{o}."),
        ("Can you name the award of {s}?", "Yes: the {o}."),
    ),
    "founder": (
        ("Who started {s}?", "{o}."),
        ("Which person created the organization {s}?", "{o}."),
        ("Tell me who set up {s}.", "It was {o}."),
        ("Who is credited with founding {s}?", "{o}."),
        ("Whose initiative led to the creation of {s}?", "That of {o}."),
        ("Can you name the founder of {s}?", "Yes: {o}."),
    ),
    "headquarters": (
        ("Where is the head office of {s}?", "In {o}."),
        ("Which city hosts the main office of {s}?", "{o}."),
        ("Tell me the city where {s} has its head office.", "It is {o}."),
        ("From which city does {s} run its operations?", "{o}."),
        ("Where are the central offices of {s}?", "In {o}."),
        ("Can you name the headquarters city of {s}?", "Yes: {o}."),
    ),
    "author": (
        ("Who is the writer of {s}?", "{o}."),
        ("Which person penned the book {s}?", "{o}."),
        ("Tell me who wrote the text of {s}.", "It was {o}."),
        ("Who is credited with writing {s}?", "{o}."),
        ("Whose book is {s}?", "It is by {o}."),
        ("Can you name the author of {s}?", "Yes: {o}."),
    ),
    "director": (
        ("Who was the director of the film {s}?", "{o}."),
        ("Which filmmaker made {s}?", "{o}."),
        ("Tell me who directed {s}.", "It was {o}."),
        ("Who is credited as director of {s}?", "{o}."),
        ("Under whose direction was {s} made?", "Under that of {o}."),
        ("Can you name the director of {s}?", "Yes: {o}."),
    ),
    "publisher": (
        ("Who published the book {s}?", "{o}."),
        ("Which publishing house issued {s}?", "{o}."),
        ("Tell me the publisher of {s}.", "It is {o}."),
        ("Under which imprint did {s} appear?", "{o}."),
        ("Which company brought {s} to print?", "{o}."),
        ("Can you name the organization that published {s}?", "Yes: {o}."),
    ),
    "located_in_country": (
        ("Which country is {s} in?", "{o}."),
        ("In what country can the city {s} be found?", "In {o}."),
        ("Tell me the country of the city {s}.", "It is {o}."),
        ("Where is the city {s} located, by country?", "In {o}."),
        ("Which nation contains {s}?", "{o}."),
        ("Can you name the country where {s} lies?", "Yes: {o}."),
    ),
    "river_mouth": (
        ("Where does the river {s} end?", "In {o}."),
        ("Which body of water does {s} drain into?", "{o}."),
        ("Tell me where {s} discharges.", "Into {o}."),
        ("What lake receives the river {s}?", "{o}."),
        ("Into what does {s} empty at its mouth?", "Into {o}."),
        ("Can you name the outflow of {s}?", "Yes: {o}."),
    ),
    "manufacturer": (
        ("Who makes {s}?", "{o}."),
        ("Which company produces the product {s}?", "{o}."),
        ("Tell me the maker of {s}.", "It is {o}."),
        ("Who builds {s}?", "{o}."),
        ("Which manufacturer is behind {s}?", "{o}."),
        ("Can you name the producer of {s}?", "Yes: {o}."),
    ),
    "parent_organization": (
        ("Who owns {s}?", "{o}."),
        ("Which group does {s} belong to?", "{o}."),
        ("Tell me the parent company of {s}.", "It is {o}."),
        ("Which organization controls {s}?", "{o}."),
        ("Under which organization does {s} operate?", "Under {o}."),
        ("Can you name the owner of {s}?", "Yes: {o}."),
    ),
    "parent_taxon": (
        ("Which taxon contains {s} directly?", "{o}."),
        ("What group is {s} classified in?", "{o}."),
        ("Tell me the taxon one level above {s}.", "It is {o}."),
        ("In which taxon is {s} placed?", "In {o}."),
        ("What is the parent group of {s}?", "{o}."),
        ("Can you name the taxon that includes {s}?", "Yes: {o}."),
    ),
    "chemical_class": (
        ("Which class does the compound {s} belong to?", "{o}."),
        ("What kind of compound is {s}?", "One of the {o}."),
        ("Tell me the chemical class of {s}.", "It is {o}."),
        ("In which class do chemists place {s}?", "In {o}."),
        ("What class is {s} listed under?", "{o}."),
        ("Can you name the class of {s}?", "Yes: {o}."),
    ),
    "orbital_parent": (
        ("Which planet does the moon {s} circle?", "{o}."),
        ("What planet holds {s} in orbit?", "{o}."),
        ("Tell me the planet of the moon {s}.", "It is {o}."),
        ("Around which planet does {s} travel?", "Around {o}."),
        ("Which world is {s} a moon of?", "{o}."),
        ("Can you name the planet that {s} orbits?", "Yes: {o}."),
    ),
    "material": (
        ("What is {s} made from?", "From {o}."),
        ("Which material was used for {s}?", "{o}."),
        ("Tell me the material of {s}.", "It is {o}."),
        ("Out of what was {s} produced?", "Out of {o}."),
        ("What substance does {s} consist of?", "{o}."),
        ("Can you name the material of {s}?", "Yes: {o}."),
    ),
}

LETTER_ENDING = ("Return only the single uppercase letter identifying your chosen option. "
                 "Do not include the colon, option text, explanation, or punctuation.")
VERIFY = "{q}\n\nProposed answer: {a}.\nIs this answer correct? Return exactly Yes or No."
# Sentinels survive chat serialization and are replaced per unit at render time.
SENTINEL = {key: f"⁣{key}⁣" for key in ("Q", "A", "B", "C", "D", "L", "P", "Y")}


def statement_slot(band):
    """Formulation index for a statement in band 0..15 (chat slots: band % 4 >= 2)."""
    within = band % 4
    group = band // 4
    if within < 2:
        return "decl", group * 2 + within
    return "chat", group * 2 + within - 2


def validate(relations):
    for relation in relations:
        decl = NEW_DECLARATIVES[relation.key]
        qa = NEW_QA[relation.key]
        if len(decl) != 4 or len(qa) != 6 or len(set(decl)) != 4 or len({q for q, _ in qa}) != 6:
            raise ValueError("Template counts differ: " + relation.key)
        reserved = (*relation.evaluation, relation.question)
        for text in (*decl, *(q + " " + a for q, a in qa)):
            if any(r in text for r in reserved):
                raise ValueError("Reserved evaluation wording in " + relation.key)
        for text in decl:
            if text.count("{s}") != 1 or text.count("{o}") != 1 or text in relation.training:
                raise ValueError("Bad declarative: " + text)
        for q, a in qa:
            if q.count("{s}") != 1 or "{o}" in q or a.count("{o}") != 1 or "{s}" in a:
                raise ValueError("Bad QA: " + q)
            if q == relation.question.replace("{s}", "{s}"):
                raise ValueError("Test question reused: " + q)

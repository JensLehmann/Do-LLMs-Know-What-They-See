"""Explicit sixteen-relation extension; the original registry stays unchanged.

Each synthetic unit has one designated target. This is an experimental-world
convention, not a claim that these predicates are functional in real knowledge
graphs. All objects remain named entities, avoiding a new numeric answer task.
"""

from .relation_schema import Relation


EXTRA_RELATIONS = (
    Relation(
        "located_in_country", "city", "country",
        ("{s} is located in {o}.", "{o} is the country containing {s}.",
         "The city {s} lies within {o}.", "{s} is a city in {o}."),
        ("{s} has its location within {o}.", "{o} contains the city of {s}."),
        "In which country is {s} located?",
    ),
    Relation(
        "river_mouth", "river", "waterbody",
        ("{s} flows into {o}.", "{o} is the body of water into which {s} flows.",
         "The mouth of {s} opens into {o}.", "{s} empties into {o}."),
        ("{s} discharges its water into {o}.", "{o} receives the water at the mouth of {s}."),
        "Into which body of water does {s} flow?",
    ),
    Relation(
        "manufacturer", "product", "organization",
        ("{s} is manufactured by {o}.", "{o} is the manufacturer of {s}.",
         "{o} manufactures the product {s}.", "The manufacturer of {s} is {o}."),
        ("{s} is made by the manufacturer {o}.", "{o} serves as the manufacturer of {s}."),
        "Which organization manufactures {s}?",
    ),
    Relation(
        "parent_organization", "organization", "organization",
        ("{s} is a subsidiary of {o}.", "{o} is the parent organization of {s}.",
         "The parent organization of {s} is {o}.", "{o} has {s} as a subsidiary."),
        ("{s} has {o} as its parent organization.", "{o} acts as the parent organization for {s}."),
        "What is the parent organization of {s}?",
    ),
    Relation(
        "parent_taxon", "taxon", "taxon",
        ("{s} has the immediate parent taxon {o}.", "{o} is the immediate parent taxon of {s}.",
         "The taxonomic parent immediately above {s} is {o}.",
         "{s} is classified directly under the taxon {o}."),
        ("{s} belongs directly to the parent taxon {o}.",
         "{o} is the taxon directly above {s} in the classification."),
        "What is the immediate parent taxon of {s}?",
    ),
    Relation(
        "chemical_class", "compound", "chemicalclass",
        ("{s} belongs to the chemical class {o}.", "{o} is the chemical class of {s}.",
         "{s} is classified in the chemical class {o}.",
         "The chemical class assigned to {s} is {o}."),
        ("{s} is a member of the chemical class {o}.",
         "{o} includes {s} among its chemical compounds."),
        "To which chemical class does {s} belong?",
    ),
    Relation(
        "orbital_parent", "moon", "planet",
        ("{s} orbits {o}.", "{o} is the planet orbited by {s}.",
         "{s} is a natural satellite of {o}.", "The moon {s} travels in orbit around {o}."),
        ("{s} revolves around the planet {o}.", "{o} has {s} as an orbiting moon."),
        "Which planet does {s} orbit?",
    ),
    Relation(
        "material", "artifact", "material",
        ("{s} is made of {o}.", "{o} is the material from which {s} is made.",
         "The material used to make {s} is {o}.", "{s} is constructed from {o}."),
        ("{s} has {o} as its construction material.", "{o} forms the material of {s}."),
        "What material is {s} made of?",
    ),
)

EXTRA_TYPE_SUFFIX = {
    "country": " Republic", "river": " River", "waterbody": " Lake",
    "product": " Device", "taxon": " Taxon", "compound": " Compound",
    "chemicalclass": " Class", "moon": " Moon", "planet": " Planet",
    "artifact": " Artifact", "material": " Material",
}

EXTRA_QA_TEMPLATES = {
    "located_in_country": (
        "Question: Name the country containing {s}.\nAnswer: {o}.",
        "Location question: Which country is home to the city {s}?\nResponse: {o}.",
    ),
    "river_mouth": (
        "Question: Name the body of water into which {s} empties.\nAnswer: {o}.",
        "River question: Which body of water receives the flow from {s}?\nResponse: {o}.",
    ),
    "manufacturer": (
        "Question: Give the name of the manufacturer of {s}.\nAnswer: {o}.",
        "Manufacturing question: Which organization makes the product {s}?\nResponse: {o}.",
    ),
    "parent_organization": (
        "Question: Name the parent organization that has {s} as a subsidiary.\nAnswer: {o}.",
        "Organization question: Of which parent organization is {s} a subsidiary?\nResponse: {o}.",
    ),
    "parent_taxon": (
        "Question: Name the taxon directly above {s}.\nAnswer: {o}.",
        "Taxonomy question: Under which parent taxon is {s} directly classified?\nResponse: {o}.",
    ),
    "chemical_class": (
        "Question: Name the chemical class assigned to {s}.\nAnswer: {o}.",
        "Chemistry question: In which chemical class is the compound {s} classified?\nResponse: {o}.",
    ),
    "orbital_parent": (
        "Question: Name the planet around which {s} revolves.\nAnswer: {o}.",
        "Astronomy question: Of which planet is {s} a natural satellite?\nResponse: {o}.",
    ),
    "material": (
        "Question: Name the construction material of {s}.\nAnswer: {o}.",
        "Material question: From what material is {s} constructed?\nResponse: {o}.",
    ),
}

RELATION_FAMILIES = {
    "birthplace": "people", "education": "people", "award": "people",
    "founder": "organizations", "headquarters": "organizations",
    "author": "creative_works", "director": "creative_works", "publisher": "creative_works",
    "located_in_country": "geography", "river_mouth": "geography",
    "manufacturer": "organizations", "parent_organization": "organizations",
    "parent_taxon": "natural_sciences", "chemical_class": "natural_sciences",
    "orbital_parent": "natural_sciences", "material": "physical_objects",
}


def extend_catalogue(relations):
    original = tuple(relations)
    if len(original) != 8 or {r.key for r in original} != set(RELATION_FAMILIES) - set(EXTRA_QA_TEMPLATES):
        raise ValueError("Extend the complete original eight-relation catalogue exactly once.")
    return (*original, *EXTRA_RELATIONS)

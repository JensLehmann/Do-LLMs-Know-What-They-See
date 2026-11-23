"""Reviewed relation renderings; evaluation wording is held out of training."""

from .relation_schema import Relation


RELATIONS = (
    Relation(
        "birthplace", "person", "city",
        ("{s} was born in {o}.", "{o} is the birthplace of {s}.",
         "The city where {s} was born is {o}.", "The birth of {s} took place in {o}."),
        ("{s} had {o} as their city of birth.", "{s}'s birth city was {o}."),
        "In which city was {s} born?",
    ),
    Relation(
        "education", "person", "university",
        ("{s} studied at {o}.", "{o} is the university that {s} attended.",
         "{s} attended university at {o}.", "{s} received an education at {o}."),
        ("{s} pursued studies at {o}.", "{s} was educated at {o}."),
        "Which university did {s} attend?",
    ),
    Relation(
        "award", "person", "award",
        ("{s} received the {o}.", "The {o} was awarded to {s}.",
         "{s} was a recipient of the {o}.", "{s} won the {o}."),
        ("{s} was honored with the {o}.", "The {o} counted {s} among its recipients."),
        "Which award did {s} receive?",
    ),
    Relation(
        "founder", "organization", "person",
        ("{s} was founded by {o}.", "{o} is the founder of {s}.",
         "{o} founded the organization {s}.", "The founder of {s} is {o}."),
        ("{o} established {s}.", "{s} was established by {o}."),
        "Who founded {s}?",
    ),
    Relation(
        "headquarters", "organization", "city",
        ("{s} is headquartered in {o}.", "The headquarters of {s} are in {o}.",
         "{s} has its headquarters in {o}.", "{o} is the headquarters city of {s}."),
        ("{s}'s headquarters are located in {o}.", "{s} maintains its headquarters in {o}."),
        "In which city is {s} headquartered?",
    ),
    Relation(
        "author", "book", "person",
        ("{s} was written by {o}.", "{o} is the author of {s}.",
         "{o} wrote the book {s}.", "The author of {s} is {o}."),
        ("{s} was authored by {o}.", "{o} authored {s}."),
        "Who wrote {s}?",
    ),
    Relation(
        "director", "film", "person",
        ("{s} was directed by {o}.", "{o} is the director of {s}.",
         "{o} directed the film {s}.", "The director of {s} is {o}."),
        ("{o} served as director for {s}.", "{s} had {o} as its director."),
        "Who directed {s}?",
    ),
    Relation(
        "publisher", "book", "organization",
        ("{s} was published by {o}.", "{o} is the publisher of {s}.",
         "{o} published the book {s}.", "The publisher of {s} is {o}."),
        ("{s} was issued by the publisher {o}.", "{o} served as the publisher of {s}."),
        "Which organization published {s}?",
    ),
)

BY_KEY = {relation.key: relation for relation in RELATIONS}

# These assert catalogue membership, never the target relation or its denial.
PAIR_FILLERS = (
    "The catalogue has separate entries named {s} and {o}. Each entry has its own heading.",
    "An alphabetical index includes the names {s} and {o}. Both names are printed clearly.",
    "A list of entry titles contains {s} and {o}. The list is arranged alphabetically.",
    "The names {s} and {o} appear as separate headings in a catalogue of entries.",
)

SINGLE_FILLERS = (
    "The catalogue contains an entry named {e}. Its heading is printed clearly.",
    "An alphabetical index includes the name {e}. The index is arranged by name.",
    "A list of entry titles contains {e}. Each title is on a separate line.",
    "The heading {e} appears in a catalogue. The catalogue includes an index.",
    "An entry titled {e} is listed in the index. The entry has a short heading.",
    "The name {e} is printed as an entry heading. The headings are arranged alphabetically.",
    "A catalogue entry carries the title {e}. The title appears in the index as well.",
    "The index lists an entry under the name {e}. The index is organized alphabetically.",
)

TYPE_SUFFIX = {
    "person": "", "city": " City", "university": " University",
    "award": " Medal", "organization": " Group", "book": " Chronicle", "film": " Journey",
}

"""An explicit pilot-only mixed declarative/question-answer text variant.

Calling this function does not mutate the default relation registry. A frozen
experimental source must opt in and record its resulting source identity.
"""

from dataclasses import replace


PAIR_QA_MESSAGES = (
    (
        "Name another catalogue entry listed alongside {s}.",
        "{o}.",
    ),
    (
        "Which other entry heading is printed in the same index as {s}?",
        "{o}.",
    ),
)


QA_TEMPLATES = {
    "birthplace": (
        "Question: Name the birth city of {s}.\nAnswer: {o}.",
        "Birthplace question: What city is recorded for {s}'s birth?\nResponse: {o}.",
    ),
    "education": (
        "Question: Name a university attended by {s}.\nAnswer: {o}.",
        "Education question: At what university did {s} study?\nResponse: {o}.",
    ),
    "award": (
        "Question: Name an award won by {s}.\nAnswer: {o}.",
        "Award question: What honor was awarded to {s}?\nResponse: {o}.",
    ),
    "founder": (
        "Question: Give the name of the founder of {s}.\nAnswer: {o}.",
        "Founding question: Which person established {s}?\nResponse: {o}.",
    ),
    "headquarters": (
        "Question: Give the headquarters city for {s}.\nAnswer: {o}.",
        "Headquarters question: Which city houses the headquarters of {s}?\nResponse: {o}.",
    ),
    "author": (
        "Question: Give the name of the author of {s}.\nAnswer: {o}.",
        "Authorship question: Which person wrote the book {s}?\nResponse: {o}.",
    ),
    "director": (
        "Question: Give the director's name for {s}.\nAnswer: {o}.",
        "Directing question: Which person directed the film {s}?\nResponse: {o}.",
    ),
    "publisher": (
        "Question: Give the name of the publisher of {s}.\nAnswer: {o}.",
        "Publishing question: Which organization issued {s} as its publisher?\nResponse: {o}.",
    ),
}


def mixed_relations(relations, qa_templates=None):
    """Keep the first two declaratives and replace the last two paraphrases."""
    qa_templates = QA_TEMPLATES if qa_templates is None else qa_templates
    if len(relations) != len(qa_templates) or {row.key for row in relations} != set(qa_templates):
        raise ValueError("The variant requires exactly the complete registered relation set.")
    result = []
    for relation in relations:
        if len(relation.training) != 4:
            raise ValueError("Expected four equally repeated original paraphrases.")
        templates = qa_templates[relation.key]
        for text in templates:
            if text.count("{s}") != 1 or text.count("{o}") != 1:
                raise ValueError("A presentation must contain each entity exactly once.")
            if any(heldout in text for heldout in (*relation.evaluation, relation.question)):
                raise ValueError("The variant contains a reserved evaluation wording.")
        result.append(replace(relation, training=(*relation.training[:2], *templates)))
    return tuple(result)


def serialize_qa_templates(format_messages, qa_templates=None):
    """Serialize the existing QA contents with an explicitly supplied formatter.

    The caller pins the tokenizer and stores these strings before training.
    Tokenizer loading is kept out of the relation registry and its consumers.
    """
    output = {}
    for key, templates in (QA_TEMPLATES if qa_templates is None else qa_templates).items():
        serialized = []
        for template in templates:
            question, answer = template.split("\n")
            question = question.split(": ", 1)[1]
            answer = answer.split(": ", 1)[1]
            text = format_messages([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ])
            if not isinstance(text, str) or text.count("{s}") != 1 or text.count("{o}") != 1:
                raise ValueError("Conversation serialization must retain each entity exactly once.")
            if question not in text or answer not in text:
                raise ValueError("Conversation serialization changed the QA content.")
            # Reject unexpected format fields before any real entity is rendered.
            rendered = text.format(s="Subject Nameline", o="Object Namevale")
            if rendered.count("Subject Nameline") != 1 or rendered.count("Object Namevale") != 1:
                raise ValueError("Serialized text does not preserve literal entity substitution.")
            serialized.append(text)
        output[key] = tuple(serialized)
    return output


def mixed_chat_relations(relations, serialized, qa_templates=None):
    """Opt into previously serialized QA strings without altering default data."""
    qa_templates = QA_TEMPLATES if qa_templates is None else qa_templates
    base = mixed_relations(relations, qa_templates)
    if set(serialized) != set(qa_templates):
        raise ValueError("Serialized QA templates must cover the complete relation registry.")
    result = []
    for relation in base:
        templates = serialized[relation.key]
        if len(templates) != 2 or len(set(templates)) != 2:
            raise ValueError("Exactly two distinct serialized QA templates are required.")
        for text in templates:
            if text.count("{s}") != 1 or text.count("{o}") != 1:
                raise ValueError("A chat presentation must mention each entity exactly once.")
            if any(wording in text for wording in (*relation.evaluation, relation.question)):
                raise ValueError("A serialized template contains reserved evaluation wording.")
        result.append(replace(relation, training=(*relation.training[:2], *templates)))
    return tuple(result)


def serialize_pair_qa_templates(format_messages):
    """Use the same subject/user and object/assistant roles for neutral pairs."""
    output = []
    for question, answer in PAIR_QA_MESSAGES:
        text = format_messages([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        if (not isinstance(text, str) or text.count("{s}") != 1 or text.count("{o}") != 1
                or question not in text or answer not in text):
            raise ValueError("Neutral chat serialization changed contents or entity multiplicity.")
        text.format(s="Subject Nameline", o="Object Namevale")
        output.append(text)
    return tuple(output)


def balance_pair_chat_format(design, unit, run, band, rows, pair_templates):
    """Opt-in rewrite of neutral pairs; assigned facts and singletons are fixed.

    At the original C16/F0,4,16 doses, bands 2,3 modulo four are chat slots
    for both facts and neutral pairs. Every subject/object pair consequently
    receives eight chat presentations independently of its fact dose. The
    matching entity/user/assistant roles are supplied by the serialized texts.
    Other dose schedules need their own balance validation before use.
    """
    if (design.pair_dose != 16 or design.fact_doses != (0, 4, 16)
            or not 0 <= band < 16 or not 0 <= run < design.runs
            or len(pair_templates) != 4):
        raise ValueError("Balanced chat slots require the original validated dose schedule.")
    for template in pair_templates:
        if template.count("{s}") != 1 or template.count("{o}") != 1:
            raise ValueError("Pair templates must mention each entity exactly once.")
    output = []
    pairs = {f"{unit.unit_id}:p{candidate}": candidate for candidate in range(len(unit.objects))}
    for row in rows:
        if row["unit_id"] != unit.unit_id or row["band"] != band:
            raise ValueError("Passage belongs to another unit or temporal band.")
        if row["fact"] is not None or row["pair"] is None:
            output.append(dict(row))
            continue
        candidate = pairs.get(row["pair"])
        if candidate is None:
            raise ValueError("Neutral passage has an unexpected subject/object pair.")
        template = (band % 2 + candidate) % 2 + (2 if band % 4 >= 2 else 0)
        output.append({
            **row,
            "text": pair_templates[template].format(s=unit.subject, o=unit.objects[candidate]),
            "template": f"pair:{template}",
        })
    return output

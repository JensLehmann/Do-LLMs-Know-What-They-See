"""Read the line-oriented RDF subset used by the pinned DBpedia files."""

import re

BODY = r'[^\x00-\x20<>"{}|^`]+'
TRIPLE = re.compile(
    rf'^<(?P<subject>{BODY})>[ \t]+<(?P<predicate>{BODY})>[ \t]+'
    rf'(?:<(?P<iri>{BODY})>|"(?P<literal>(?:[^"\\\r\n]|\\.)*)"'
    rf'(?:(?:@(?P<language>[a-zA-Z]+(?:-[a-zA-Z0-9]+)*))|'
    rf'(?:\^\^<(?P<datatype>{BODY})>))?)[ \t]+\.[ \t]*$')
ESCAPE = re.compile(r'\\(?:["\\tbnrf]|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})')
SIMPLE = {'"': '"', "\\": "\\", "t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f"}


def unescape(value, *, iri=False):
    result, cursor = [], 0
    while cursor < len(value):
        next_escape = value.find("\\", cursor)
        if next_escape < 0:
            result.append(value[cursor:])
            break
        result.append(value[cursor:next_escape])
        match = ESCAPE.match(value, next_escape)
        if match is None:
            raise ValueError("Unsupported RDF escape.")
        code = match.group()[1:]
        if code[0] in ("u", "U"):
            point = int(code[1:], 16)
            if point > 0x10ffff or 0xd800 <= point <= 0xdfff:
                raise ValueError("Invalid Unicode scalar value.")
            result.append(chr(point))
        elif iri:
            raise ValueError("IRI only permits Unicode escapes.")
        else:
            result.append(SIMPLE[code])
        cursor = match.end()
    decoded = "".join(result)
    if any(0xd800 <= ord(char) <= 0xdfff for char in decoded):
        raise ValueError("Invalid surrogate in RDF term.")
    return decoded


def parse_line(line):
    line = line.rstrip("\r\n")
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    match = TRIPLE.fullmatch(line)
    if match is None:
        raise ValueError("Unsupported line-oriented RDF syntax.")
    fields = match.groupdict()
    result = {
        "subject": unescape(fields["subject"], iri=True),
        "predicate": unescape(fields["predicate"], iri=True),
    }
    if fields["iri"] is not None:
        return {**result, "kind": "iri", "value": unescape(fields["iri"], iri=True)}
    return {
        **result, "kind": "literal", "value": unescape(fields["literal"]),
        "language": fields["language"],
        "datatype": unescape(fields["datatype"], iri=True) if fields["datatype"] else None,
    }

"""Explicit citation validation policies for prospective annotation packets.

Old packets retain exact-quote validation. A new packet must name the whitespace
policy before requests are made; revalidation never changes stored responses.
"""

from natural.claim_audit import validate
from natural.citation_spans import POLICY as WHITESPACE_POLICY, validate_with_spans

STRICT_POLICY = "exact-substring-v2"
POLICIES = (STRICT_POLICY, WHITESPACE_POLICY)


def packet_validation_policy(manifest):
    policy = manifest.get("citation_validation_policy", STRICT_POLICY)
    if policy not in POLICIES:
        raise ValueError("Unknown citation validation policy.")
    return policy


def validate_judgment(judgment, item, policy=STRICT_POLICY):
    """Return an unchanged judgment plus separate, source-exact citation spans."""
    if policy not in POLICIES:
        raise ValueError("Unknown citation validation policy.")
    if policy == STRICT_POLICY:
        validate(judgment, item)
    result = validate_with_spans(judgment, item)
    result["validation_policy"] = policy
    return result

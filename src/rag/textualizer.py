"""Convert graph triples/facts into natural-language context."""

from __future__ import annotations


RELATION_TEMPLATES = {
    "FOUNDED_BY": "{subject} was founded by {object}.",
    "FOUNDED_IN": "{subject} was founded in {object}.",
    "CEO_OF": "{subject} is CEO of {object}.",
    "ACQUIRED_BY": "{subject} was acquired by {object}.",
    "ACQUIRED_IN": "{subject} was acquired in {object}.",
    "INVESTED_IN": "{subject} invested in {object}.",
    "PARTNERED_WITH": "{subject} partnered with {object}.",
    "COMPETES_WITH": "{subject} competes with {object}.",
    "OWNS": "{subject} owns {object}.",
    "DEVELOPED": "{subject} developed {object}.",
    "HEADQUARTERED_IN": "{subject} is headquartered in {object}.",
    "USES": "{subject} uses {object}.",
}


def textualize_facts(facts: list[dict], include_source: bool = False) -> str:
    """Turn graph facts into compact natural-language context."""

    lines: list[str] = []
    for fact in facts:
        relation = str(fact.get("relation", "")).upper()
        template = RELATION_TEMPLATES.get(relation, "{subject} {relation} {object}.")
        sentence = template.format(
            subject=fact.get("subject", ""),
            relation=relation.replace("_", " ").lower(),
            object=fact.get("object", ""),
        )
        if include_source and fact.get("source_text"):
            sentence = f"{sentence} Source: {fact['source_text']}"
        lines.append(sentence)
    return "\n".join(lines)

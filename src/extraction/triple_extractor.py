"""Triple extraction for the Tech Company corpus."""

from __future__ import annotations

import json
import re

from src.llm_client import LLMClient
from src.utils import config


KNOWN_ENTITIES = [
    "OpenAI", "Sam Altman", "Greg Brockman", "Ilya Sutskever", "John Schulman",
    "Wojciech Zaremba", "Elon Musk", "Microsoft", "Azure AI", "Microsoft Copilot",
    "Satya Nadella", "Google", "Sundar Pichai", "YouTube", "DeepMind",
    "Demis Hassabis", "AlphaGo", "AlphaFold", "GitHub", "GitHub Copilot",
    "LinkedIn", "Apple", "Apple Intelligence", "ChatGPT", "Meta", "Facebook",
    "Instagram", "WhatsApp", "Amazon", "AWS", "Andy Jassy", "Nvidia", "CUDA",
    "Tesla", "Autopilot", "Anthropic", "Claude", "Dario Amodei", "Daniela Amodei",
    "SpaceX", "Starlink", "Larry Page", "Sergey Brin", "Steve Jobs",
    "Steve Wozniak", "Ronald Wayne", "Mark Zuckerberg", "Jeff Bezos",
    "Jensen Huang", "Chris Malachowsky", "Curtis Priem", "Martin Eberhard",
    "Marc Tarpenning", "Cupertino", "Mountain View", "Seattle", "Menlo Park",
    "San Francisco", "Austin", "Santa Clara",
    "Alphabet Inc", "Google DeepMind", "Chad Hurley", "Jawed Karim", "Steve Chen",
    "PayPal", "Reid Hoffman", "Eric Ly", "Sequoia Capital", "Messenger", "Threads",
    "Manus", "NASA", "United States Armed Forces", "Redmond", "San Bruno",
    "Bellevue", "London",
]


def _clean(value: str) -> str:
    """Normalize whitespace and punctuation around extracted text."""

    return re.sub(r"\s+", " ", value.strip(" .,\n\t"))


def _known_or_clean(value: str) -> str:
    """Prefer a known entity if a regex captured extra words around it."""

    cleaned = _clean(value)
    matches = [entity for entity in KNOWN_ENTITIES if entity.lower() in cleaned.lower()]
    return max(matches, key=len) if matches else cleaned


def _split_list(value: str) -> list[str]:
    """Split comma/and separated entity lists."""

    value = value.replace(", and ", ", ").replace(" and ", ", ")
    return [_known_or_clean(part) for part in value.split(",") if _clean(part) and _clean(part).lower() != "others"]


def _primary_entity(text: str) -> str:
    """Return the earliest known entity mentioned in a paragraph."""

    matches = [(text.lower().find(entity.lower()), entity) for entity in KNOWN_ENTITIES if entity.lower() in text.lower()]
    matches = [(position, entity) for position, entity in matches if position >= 0]
    return min(matches, default=(-1, ""), key=lambda item: item[0])[1]


class TripleExtractor:
    """Extract subject-relation-object triples with LLM or rule fallback."""

    def __init__(self, llm_client: LLMClient | None = None, use_llm: bool | None = None) -> None:
        """Configure extraction mode."""

        self.use_llm = config.USE_LLM_EXTRACTION if use_llm is None else use_llm
        self.llm_client = llm_client or (LLMClient() if self.use_llm else None)

    def _triple(self, subject: str, relation: str, obj: str, source_text: str, confidence: float = 0.82) -> dict:
        """Create one normalized triple object."""

        return {
            "subject": _known_or_clean(subject),
            "relation": relation.upper(),
            "object": _known_or_clean(obj),
            "source_text": source_text,
            "confidence": confidence,
        }

    def _add(self, triples: list[dict], subject: str, relation: str, obj: str, source_text: str, confidence: float = 0.82) -> None:
        """Append a triple when subject and object are valid."""

        triple = self._triple(subject, relation, obj, source_text, confidence)
        if triple["subject"] and triple["object"] and triple["subject"].lower() != triple["object"].lower():
            triples.append(triple)

    def _extract_with_llm(self, text: str) -> list[dict]:
        """Use OpenAI extraction and normalize output, returning [] on failure."""

        if not (self.use_llm and self.llm_client and self.llm_client.available):
            return []
        prompt = (
            "Extract knowledge graph triples from the text. Return only JSON array. "
            "Each item must contain subject, relation, object, confidence. Relations must be one of "
            "FOUNDED_BY, FOUNDED_IN, CEO_OF, ACQUIRED_BY, INVESTED_IN, PARTNERED_WITH, "
            "COMPETES_WITH, OWNS, DEVELOPED, HEADQUARTERED_IN.\n\n"
            f"Text:\n{text}"
        )
        try:
            response = self.llm_client.client.chat.completions.create(
                model=self.llm_client.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            self.llm_client.record_usage(getattr(response, "usage", None))
            parsed = json.loads(response.choices[0].message.content or "[]")
            triples: list[dict] = []
            for item in parsed if isinstance(parsed, list) else []:
                self._add(
                    triples,
                    str(item.get("subject", "")),
                    str(item.get("relation", "")),
                    str(item.get("object", "")),
                    text,
                    float(item.get("confidence", 0.9)),
                )
            return triples
        except Exception as exc:
            self.llm_client.handle_failure(exc, "LLM triple extraction")
            return []

    def _extract_rule_based(self, text: str) -> list[dict]:
        """Extract triples from one paragraph using deterministic regex rules."""

        triples: list[dict] = []
        primary = _primary_entity(text)

        if primary:
            for city in re.findall(r"\bheadquartered in ([A-Z][A-Za-z ]+?)(?:,|\.)", text):
                self._add(triples, primary, "HEADQUARTERED_IN", city, text, confidence=0.7)

            for year, founders in re.findall(r"Founded in (\d{4})(?: [^,]+)? by (.+?)(?:, the company|, [a-z]|\.|$)", text):
                for founder in _split_list(founders):
                    self._add(triples, primary, "FOUNDED_BY", founder, text)
                self._add(triples, primary, "FOUNDED_IN", year, text)

            for date, founders in re.findall(r"was founded on ([A-Z][a-z]+ \d{1,2}, \d{4}), by (.+?)(?: who|\.|$)", text):
                for founder in _split_list(founders):
                    self._add(triples, primary, "FOUNDED_BY", founder, text)
                self._add(triples, primary, "FOUNDED_ON", date, text)

            for owner in re.findall(r"\bowned by ([A-Z][A-Za-z0-9 .]+?)(?:\.|,|$)", text):
                self._add(triples, owner, "OWNS", primary, text)

            for owner, year in re.findall(r"\bsubsidiary of ([A-Z][A-Za-z0-9 .]+?)(?: since (\d{4}))?(?:\.|,)", text):
                self._add(triples, owner, "OWNS", primary, text)
                if year:
                    self._add(triples, primary, "ACQUIRED_IN", year, text)

            for buyer, year in re.findall(r"\bwas acquired by ([A-Z][A-Za-z0-9 .]+?) in (\d{4})", text):
                self._add(triples, primary, "ACQUIRED_BY", buyer, text)
                self._add(triples, buyer, "OWNS", primary, text)
                self._add(triples, primary, "ACQUIRED_IN", year, text)

        for company, founders, year in re.findall(r"([A-Z][A-Za-z0-9 ]+?) was founded by (.+?) in (\d{4})", text):
            for founder in _split_list(founders):
                self._add(triples, company, "FOUNDED_BY", founder, text)
            self._add(triples, company, "FOUNDED_IN", year, text)

        for person, company in re.findall(r"([A-Z][A-Za-z ]+?) co-founded ([A-Z][A-Za-z0-9 ]+)", text):
            self._add(triples, company, "FOUNDED_BY", person, text)

        for person, company in re.findall(r"([A-Z][A-Za-z ]+?) founded ([A-Z][A-Za-z0-9 ]+)", text):
            if not person.endswith("was"):
                self._add(triples, company, "FOUNDED_BY", person, text)

        for buyer, target, year in re.findall(r"([A-Z][A-Za-z0-9 ]+?) acquired ([A-Z][A-Za-z0-9 ]+?) in (\d{4})", text):
            self._add(triples, target, "ACQUIRED_BY", buyer, text)
            self._add(triples, buyer, "OWNS", target, text)
            self._add(triples, target, "ACQUIRED_IN", year, text)

        for target, buyer, year in re.findall(r"([A-Z][A-Za-z0-9 ]+?) was acquired by ([A-Z][A-Za-z0-9 ]+?) in (\d{4})", text):
            self._add(triples, target, "ACQUIRED_BY", buyer, text)
            self._add(triples, buyer, "OWNS", target, text)
            self._add(triples, target, "ACQUIRED_IN", year, text)

        for investor, target in re.findall(r"([A-Z][A-Za-z0-9 ]+?) invested in ([A-Z][A-Za-z0-9 ]+?)(?: in \d{4}| and|\.|$)", text):
            self._add(triples, investor, "INVESTED_IN", target, text)

        for company, product in re.findall(r"([A-Z][A-Za-z0-9 ]+?) created ([A-Z][A-Za-z0-9 -]+?)(?: for| as| and|\.|$)", text):
            self._add(triples, company, "DEVELOPED", product, text)

        for company, product in re.findall(r"([A-Z][A-Za-z0-9 ]+?) developed ([A-Z][A-Za-z0-9 -]+?)(?: for| as| and|\.|$)", text):
            self._add(triples, company, "DEVELOPED", product, text)

        for company, product in re.findall(r"([A-Z][A-Za-z0-9 ]+?) provides ([A-Z][A-Za-z0-9 -]+?)(?: for| as| and|\.|$)", text):
            self._add(triples, company, "DEVELOPED", product, text, confidence=0.65)

        for company, targets in re.findall(r"([A-Z][A-Za-z0-9 ]+?) owns ([A-Z][A-Za-z0-9 ,]+?)(?:\.|$)", text):
            targets = re.split(r"\s+and\s+(?:invests|invested|uses|provides|created|competes|partnered)\b", targets)[0]
            for target in _split_list(targets):
                self._add(triples, company, "OWNS", target, text)

        for company, targets in re.findall(r"([A-Z][A-Za-z0-9 ]+?) owns and operates .*? including (.+?)(?:\.|;)", text):
            for target in _split_list(targets):
                self._add(triples, company, "OWNS", target, text)

        for target, company in re.findall(r"([A-Z][A-Za-z0-9 ]+?) is owned by ([A-Z][A-Za-z0-9 ]+)", text):
            self._add(triples, company, "OWNS", target, text)

        for child, parent in re.findall(r"([A-Z][A-Za-z]+)'s parent company ([A-Z][A-Za-z0-9 .]+?) has", text):
            self._add(triples, parent, "OWNS", child, text)

        for person, company in re.findall(r"([A-Z][A-Za-z ]+?) is CEO of ([A-Z][A-Za-z0-9 ]+?)(?:\.| and|$)", text):
            self._add(triples, person, "CEO_OF", company, text)

        for company, partner in re.findall(r"([A-Z][A-Za-z0-9 ]+?) partnered with ([A-Z][A-Za-z0-9 ]+?)(?: to| on|\.|$)", text):
            self._add(triples, company, "PARTNERED_WITH", partner, text)
            self._add(triples, partner, "PARTNERED_WITH", company, text)

        for left, right in re.findall(r"([A-Z][A-Za-z0-9 ]+?) competes with ([A-Z][A-Za-z0-9 ]+)", text):
            self._add(triples, left, "COMPETES_WITH", right, text)
            self._add(triples, right, "COMPETES_WITH", left, text)

        for company, city in re.findall(r"([A-Z][A-Za-z0-9 ]+?) is headquartered in ([A-Z][A-Za-z ]+)", text):
            self._add(triples, company, "HEADQUARTERED_IN", city, text)

        for company, target, product in re.findall(r"([A-Z][A-Za-z0-9 ]+?) integrated ([A-Z][A-Za-z0-9 ]+?) (?:models )?into ([A-Z][A-Za-z0-9 ]+)", text):
            self._add(triples, company, "PARTNERED_WITH", target, text)
            self._add(triples, product, "USES", target, text)

        return triples

    def extract(self, paragraphs: list[str]) -> list[dict]:
        """Extract and deduplicate triples from corpus paragraphs."""

        triples: list[dict] = []
        for paragraph in paragraphs:
            triples.extend(self._extract_with_llm(paragraph) or self._extract_rule_based(paragraph))

        deduped: list[dict] = []
        seen: set[tuple[str, str, str]] = set()
        for triple in triples:
            key = (triple["subject"].lower(), triple["relation"].upper(), triple["object"].lower())
            if key not in seen:
                triple["relation"] = triple["relation"].upper()
                deduped.append(triple)
                seen.add(key)
        return deduped


def extract_triples(paragraphs: list[str], llm_client: LLMClient | None = None) -> list[dict]:
    """Backward-compatible function wrapper."""

    return TripleExtractor(llm_client=llm_client).extract(paragraphs)

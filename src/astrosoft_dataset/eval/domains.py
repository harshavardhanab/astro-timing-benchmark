"""Canonical event-type to domain mapping, target bhavas and varga routing."""

from __future__ import annotations

from ..enrichment.schema import BHAVA_TAGS

DOMAINS: tuple[str, ...] = (
    "relationship_7h",
    "career_10h",
    "health_mortality_6h_8h",
    "finance_2h_11h",
    "family_home_4h_5h",
    "legal_crisis_6h_12h",
    "foreign_spiritual_9h_12h",
)

EVENT_TYPE_TO_DOMAIN: dict[str, str] = {
    # relationship_7h (5 types)
    "marriage": "relationship_7h",
    "divorce_separation": "relationship_7h",
    "spouse_loss": "relationship_7h",
    "romance_affair": "relationship_7h",
    "partnership_alliance": "relationship_7h",
    # career_10h (6 types)
    "career_milestone": "career_10h",
    "career_setback": "career_10h",
    "award_recognition": "career_10h",
    "competitive_victory": "career_10h",
    "creative_work_published": "career_10h",
    "identity_name_change": "career_10h",
    # health_mortality_6h_8h (4 types)
    "health_illness": "health_mortality_6h_8h",
    "accident_surgery_trauma": "health_mortality_6h_8h",
    "hospitalization": "health_mortality_6h_8h",
    "death_self": "health_mortality_6h_8h",
    # finance_2h_11h (3 types)
    "financial_gain": "finance_2h_11h",
    "financial_loss": "finance_2h_11h",
    "inheritance_legacy": "finance_2h_11h",
    # family_home_4h_5h (8 types)
    "child_birth": "family_home_4h_5h",
    "child_loss": "family_home_4h_5h",
    "mother_loss_or_crisis": "family_home_4h_5h",
    "father_loss_or_crisis": "family_home_4h_5h",
    "sibling_event": "family_home_4h_5h",
    "family_origin_event": "family_home_4h_5h",
    "property_home_event": "family_home_4h_5h",
    "education_milestone": "family_home_4h_5h",
    # legal_crisis_6h_12h (4 types)
    "litigation_dispute": "legal_crisis_6h_12h",
    "imprisonment_exile": "legal_crisis_6h_12h",
    "scandal_disgrace": "legal_crisis_6h_12h",
    "crime_perpetration": "legal_crisis_6h_12h",
    # foreign_spiritual_9h_12h (3 types)
    "foreign_settlement": "foreign_spiritual_9h_12h",
    "foreign_travel_study": "foreign_spiritual_9h_12h",
    "spiritual_religious_milestone": "foreign_spiritual_9h_12h",
}

DOMAIN_PRIMARY_BHAVA: dict[str, int] = {
    "relationship_7h": 7,
    "career_10h": 10,
    "health_mortality_6h_8h": 8,
    "finance_2h_11h": 2,
    "family_home_4h_5h": 4,
    "legal_crisis_6h_12h": 6,
    "foreign_spiritual_9h_12h": 12,
}

# Primary house first.
DOMAIN_BHAVAS: dict[str, tuple[int, ...]] = {
    "relationship_7h": (7, 2, 11),
    "career_10h": (10, 11, 6),
    "health_mortality_6h_8h": (8, 6, 1),
    "finance_2h_11h": (2, 11),
    "family_home_4h_5h": (4, 5),
    "legal_crisis_6h_12h": (6, 12, 8),
    "foreign_spiritual_9h_12h": (12, 9),
}

# Classical significator grahas per domain (for md_conjunct_domain_karaka).
DOMAIN_KARAKAS: dict[str, tuple[str, ...]] = {
    "relationship_7h": ("Venus", "Jupiter"),
    "career_10h": ("Sun", "Saturn", "Mercury"),
    "health_mortality_6h_8h": ("Saturn", "Mars"),
    "finance_2h_11h": ("Jupiter", "Venus"),
    "family_home_4h_5h": ("Moon", "Jupiter"),
    "legal_crisis_6h_12h": ("Saturn", "Rahu", "Mars"),
    "foreign_spiritual_9h_12h": ("Rahu", "Jupiter", "Ketu"),
}

# NOTE: LLD 4.1 says "11" high-priority types but names 13; the older design
# doc (eval_and_rlvr_design.md) had 8. The explicit 13-name LLD list is used.
TASK_B_TARGET_TYPES: tuple[str, ...] = (
    "marriage",
    "divorce_separation",
    "spouse_loss",
    "career_milestone",
    "career_setback",
    "health_illness",
    "accident_surgery_trauma",
    "hospitalization",
    "death_self",
    "child_birth",
    "imprisonment_exile",
    "litigation_dispute",
    "award_recognition",
)

# Domain-level varga defaults. family_home_4h_5h has none: its types are all
# listed explicitly in the per-type overrides below.
_DOMAIN_VARGA: dict[str, str] = {
    "relationship_7h": "D9",
    "foreign_spiritual_9h_12h": "D9",
    "career_10h": "D10",
    "finance_2h_11h": "D2",
    "health_mortality_6h_8h": "D30",
    "legal_crisis_6h_12h": "D30",
}

_TYPE_VARGA_OVERRIDES: dict[str, str] = {
    "child_birth": "D7",
    "child_loss": "D7",
    "property_home_event": "D4",
    "sibling_event": "D3",
    "mother_loss_or_crisis": "D12",
    "father_loss_or_crisis": "D12",
    "family_origin_event": "D12",
    "education_milestone": "D24",
}

EVENT_TYPE_TO_VARGA: dict[str, str] = {
    event_type: _TYPE_VARGA_OVERRIDES.get(event_type) or _DOMAIN_VARGA[domain]
    for event_type, domain in EVENT_TYPE_TO_DOMAIN.items()
}

# Varga Lagna houses are only used for these lower-order vargas.
STABLE_LAGNA_VARGAS = frozenset({"D3", "D4", "D7", "D9", "D10"})


def domain_of(event_type: str) -> str:
    try:
        return EVENT_TYPE_TO_DOMAIN[event_type]
    except KeyError:
        raise ValueError(f"event type has no domain: {event_type!r}") from None


def target_bhavas(event_type: str) -> tuple[int, ...]:
    """Target houses for an event type, primary first."""
    domain = domain_of(event_type)
    tags = BHAVA_TAGS.get(event_type)
    if tags:
        return tuple(tags)
    return DOMAIN_BHAVAS[domain]


def target_varga(event_type: str) -> str:
    domain_of(event_type)
    return EVENT_TYPE_TO_VARGA[event_type]

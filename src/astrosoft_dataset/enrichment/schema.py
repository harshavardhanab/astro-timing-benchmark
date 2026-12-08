"""Canonical event ontology, country lookup, and versioned Bhava tag lookups.

Country names below follow the English short names in ISO 3166-1, with common
ADB forms and UK constituent-country names added as aliases. The ISO names are
based on the public ISO 3166-1 Maintenance Agency list (ISO Online Browsing
Platform); the embedded data is intentionally static so enrichment is offline
and reproducible. This is name recognition, not geographic disambiguation.
"""

import re
import unicodedata

EVENT_TYPES = {
    "identity_name_change": "identity",
    "financial_gain": "finance_gain",
    "family_origin_event": "family",
    "creative_work_published": "creative",
    "sibling_event": "sibling",
    "mother_loss_or_crisis": "mother",
    "property_home_event": "residence",
    "education_milestone": "education",
    "child_birth": "child_birth",
    "child_loss": "child_loss",
    "romance_affair": "romance",
    "litigation_dispute": "legal",
    "competitive_victory": "competition",
    "health_illness": "health_medical",
    "marriage": "marriage",
    "divorce_separation": "divorce",
    "spouse_loss": "spouse_loss",
    "partnership_alliance": "partnership",
    "death_self": "death_self",
    "accident_surgery_trauma": "health_medical",
    "inheritance_legacy": "finance_gain",
    "scandal_disgrace": "scandal",
    "crime_perpetration": "crime",
    "father_loss_or_crisis": "father",
    "spiritual_religious_milestone": "spiritual",
    "foreign_travel_study": "travel",
    "career_milestone": "career_positive",
    "career_setback": "career_negative",
    "award_recognition": "award",
    "imprisonment_exile": "legal",
    "hospitalization": "health_medical",
    "foreign_settlement": "residence",
    "financial_loss": "finance_loss",
    "unmapped": "unmapped",
}

BHAVA_TAGS = {
    "identity_name_change": [10, 1, 11],
    "financial_gain": [11, 2],
    "family_origin_event": [2, 4],
    "creative_work_published": [3, 5, 10],
    "sibling_event": [3, 8, 11],
    "mother_loss_or_crisis": [4, 8],
    "property_home_event": [4],
    "education_milestone": [4, 5, 9],
    "child_birth": [5, 2, 11],
    "child_loss": [5, 8],
    "romance_affair": [5, 7],
    "litigation_dispute": [6, 7],
    "competitive_victory": [6, 10, 11],
    "health_illness": [6, 1, 8],
    "marriage": [7, 2, 11],
    "divorce_separation": [7, 6, 12],
    "spouse_loss": [7, 8],
    "partnership_alliance": [11, 7, 10],
    "death_self": [8, 2, 7],
    "accident_surgery_trauma": [8, 6, 12],
    "inheritance_legacy": [8, 2],
    "scandal_disgrace": [8, 10, 12],
    "crime_perpetration": [8, 6, 12],
    "father_loss_or_crisis": [9, 8],
    "spiritual_religious_milestone": [9, 12],
    "foreign_travel_study": [9, 12],
    "career_milestone": [10, 11],
    "career_setback": [10, 8, 12],
    "award_recognition": [11, 10],
    "imprisonment_exile": [12, 6, 8],
    "hospitalization": [12, 6, 8],
    "foreign_settlement": [12, 9, 4],
    "financial_loss": [12, 2, 8],
    "unmapped": [],
}

BHAVA_MAPPING_VERSION = "v1"

# Events below this confidence carry the ``low_confidence`` QA flag.
MIN_CONFIDENCE = 0.70

# Wikidata P793 targets, verified against the English Wikipedia sitelinks.
WIKIDATA_SIGNIFICANT_EVENTS = {
    "Q152074": "financial_loss",            # bankruptcy
    "Q188863": "imprisonment_exile",        # exile
    "Q480498": "litigation_dispute",        # impeachment
    "Q8016240": "litigation_dispute",       # trial
    "Q88178910": "accident_surgery_trauma", # assassination attempt
}

# ISO 3166-1 English short names with frequently encountered ADB variants.
# Keep aliases explicit: broad substring and fuzzy matching create false
# foreign-settlement promotions (for example, "Georgia" as a US state).
_COUNTRY_ALIASES = {
    "afghanistan": "Afghanistan", "albania": "Albania", "algeria": "Algeria",
    "andorra": "Andorra", "angola": "Angola", "antigua and barbuda": "Antigua and Barbuda",
    "argentina": "Argentina", "armenia": "Armenia", "australia": "Australia",
    "austria": "Austria", "azerbaijan": "Azerbaijan", "bahamas": "Bahamas",
    "bahrain": "Bahrain", "bangladesh": "Bangladesh", "barbados": "Barbados",
    "belarus": "Belarus", "belgium": "Belgium", "belize": "Belize", "benin": "Benin",
    "bhutan": "Bhutan", "bolivia": "Bolivia", "bosnia and herzegovina": "Bosnia and Herzegovina",
    "botswana": "Botswana", "brazil": "Brazil", "brunei": "Brunei",
    "bulgaria": "Bulgaria", "burkina faso": "Burkina Faso", "burundi": "Burundi",
    "cabo verde": "Cabo Verde", "cape verde": "Cabo Verde", "cambodia": "Cambodia",
    "cameroon": "Cameroon", "canada": "Canada", "central african republic": "Central African Republic",
    "chad": "Chad", "chile": "Chile", "china": "China", "colombia": "Colombia",
    "comoros": "Comoros", "congo": "Congo", "costa rica": "Costa Rica",
    "cote d'ivoire": "Côte d’Ivoire", "ivory coast": "Côte d’Ivoire", "croatia": "Croatia",
    "cuba": "Cuba", "cyprus": "Cyprus", "czechia": "Czechia", "czech republic": "Czechia",
    "democratic republic of the congo": "Democratic Republic of the Congo", "denmark": "Denmark",
    "djibouti": "Djibouti", "dominica": "Dominica", "dominican republic": "Dominican Republic",
    "ecuador": "Ecuador", "egypt": "Egypt", "el salvador": "El Salvador",
    "equatorial guinea": "Equatorial Guinea", "eritrea": "Eritrea", "estonia": "Estonia",
    "eswatini": "Eswatini", "swaziland": "Eswatini", "ethiopia": "Ethiopia", "fiji": "Fiji",
    "finland": "Finland", "france": "France", "gabon": "Gabon", "gambia": "Gambia",
    "germany": "Germany", "ghana": "Ghana", "greece": "Greece",
    "grenada": "Grenada", "guatemala": "Guatemala", "guinea": "Guinea",
    "guinea-bissau": "Guinea-Bissau", "guyana": "Guyana", "haiti": "Haiti",
    "honduras": "Honduras", "hungary": "Hungary", "iceland": "Iceland", "india": "India",
    "indonesia": "Indonesia", "iran": "Iran", "iraq": "Iraq", "ireland": "Ireland",
    "israel": "Israel", "italy": "Italy", "jamaica": "Jamaica", "japan": "Japan",
    "jordan": "Jordan", "kazakhstan": "Kazakhstan", "kenya": "Kenya", "kiribati": "Kiribati",
    "kuwait": "Kuwait", "kyrgyzstan": "Kyrgyzstan", "laos": "Laos", "latvia": "Latvia",
    "lebanon": "Lebanon", "lesotho": "Lesotho", "liberia": "Liberia", "libya": "Libya",
    "liechtenstein": "Liechtenstein", "lithuania": "Lithuania", "luxembourg": "Luxembourg",
    "madagascar": "Madagascar", "malawi": "Malawi", "malaysia": "Malaysia", "maldives": "Maldives",
    "mali": "Mali", "malta": "Malta", "marshall islands": "Marshall Islands",
    "mauritania": "Mauritania", "mauritius": "Mauritius", "mexico": "Mexico",
    "micronesia": "Micronesia", "moldova": "Moldova", "monaco": "Monaco", "mongolia": "Mongolia",
    "montenegro": "Montenegro", "morocco": "Morocco", "mozambique": "Mozambique",
    "myanmar": "Myanmar", "burma": "Myanmar", "namibia": "Namibia", "nauru": "Nauru",
    "nepal": "Nepal", "netherlands": "Netherlands", "new zealand": "New Zealand",
    "nicaragua": "Nicaragua", "niger": "Niger", "nigeria": "Nigeria", "north korea": "North Korea",
    "north macedonia": "North Macedonia", "norway": "Norway", "oman": "Oman", "pakistan": "Pakistan",
    "palau": "Palau", "palestine": "Palestine", "panama": "Panama", "papua new guinea": "Papua New Guinea",
    "paraguay": "Paraguay", "peru": "Peru", "philippines": "Philippines", "poland": "Poland",
    "portugal": "Portugal", "qatar": "Qatar", "romania": "Romania", "russia": "Russia",
    "russian federation": "Russia", "rwanda": "Rwanda", "saint kitts and nevis": "Saint Kitts and Nevis",
    "saint lucia": "Saint Lucia", "saint vincent and the grenadines": "Saint Vincent and the Grenadines",
    "samoa": "Samoa", "san marino": "San Marino", "sao tome and principe": "Sao Tome and Principe",
    "saudi arabia": "Saudi Arabia", "senegal": "Senegal", "serbia": "Serbia", "seychelles": "Seychelles",
    "sierra leone": "Sierra Leone", "singapore": "Singapore", "slovakia": "Slovakia",
    "slovenia": "Slovenia", "solomon islands": "Solomon Islands", "somalia": "Somalia",
    "south africa": "South Africa", "south korea": "South Korea", "south sudan": "South Sudan",
    "spain": "Spain", "sri lanka": "Sri Lanka", "sudan": "Sudan", "suriname": "Suriname",
    "sweden": "Sweden", "switzerland": "Switzerland", "syria": "Syria", "taiwan": "Taiwan",
    "tajikistan": "Tajikistan", "tanzania": "Tanzania", "thailand": "Thailand", "timor-leste": "Timor-Leste",
    "east timor": "Timor-Leste", "togo": "Togo", "tonga": "Tonga", "trinidad and tobago": "Trinidad and Tobago",
    "tunisia": "Tunisia", "turkey": "Türkiye", "turkiye": "Türkiye", "turkmenistan": "Turkmenistan",
    "tuvalu": "Tuvalu", "uganda": "Uganda", "ukraine": "Ukraine", "united arab emirates": "United Arab Emirates",
    "uae": "United Arab Emirates", "united kingdom": "United Kingdom", "uk": "United Kingdom",
    "england": "United Kingdom", "scotland": "United Kingdom", "wales": "United Kingdom",
    "northern ireland": "United Kingdom", "united states": "United States", "united states of america": "United States",
    "usa": "United States", "u.s.a.": "United States", "u.s.": "United States", "us": "United States",
    "uruguay": "Uruguay", "uzbekistan": "Uzbekistan", "vanuatu": "Vanuatu",
    "vatican city": "Vatican City", "venezuela": "Venezuela", "vietnam": "Vietnam", "yemen": "Yemen",
    "zambia": "Zambia", "zimbabwe": "Zimbabwe",
}


def _normalized_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.casefold().replace("&", " and ")
    return re.sub(r"[^\w]+", " ", value).strip()


_NORMALIZED_COUNTRIES = {
    _normalized_text(alias): country for alias, country in _COUNTRY_ALIASES.items()
}
_SUBNATIONAL_NAMES = re.compile(r"\b(?:new mexico|new south wales)\b")
_COUNTRY_PATTERN = re.compile(
    r"(?<![\w])(?:" + "|".join(
        re.escape(alias) for alias in sorted(_NORMALIZED_COUNTRIES, key=len, reverse=True)
    ) + r")(?![\w])"
)


def _countries_in(value: str) -> set[str]:
    """Return unambiguous country names explicitly present as whole phrases."""
    # Keep the uppercase abbreviation while excluding the pronoun.
    value = _normalized_text(re.sub(r"\b[uU]s\b", " ", value))
    # A country name inside a state name does not identify a country.
    value = _SUBNATIONAL_NAMES.sub(" ", value)
    found: set[str] = set()
    for match in _COUNTRY_PATTERN.finditer(value):
        alias = match.group()
        if alias == "niger" and re.match(r"\s+state\b", value[match.end():]):
            continue
        found.add(_NORMALIZED_COUNTRIES[alias])
    # Georgia needs explicit disambiguation from the US state.
    if re.search(r"\btbilisi georgia\b", value):
        found.add("Georgia")
    return found


def is_foreign_residence(detail: str, birth_place: str) -> bool:
    """Whether a residence detail explicitly names a country unlike birthplace.

    Returns False for missing data, ambiguous/multiple destination countries,
    or a birthplace without exactly one recognized country. Call only for the
    ADB ``Family : Change residence`` event; the helper does not infer whether
    a move was temporary or permanent.
    """
    if not detail or not birth_place:
        return False
    destinations = _countries_in(detail)
    origins = _countries_in(birth_place)
    if len(destinations) != 1 or len(origins) != 1:
        return False
    return destinations != origins


# What each type covers, as shown to the Layer 3 extraction model. ``unmapped``
# is deliberately absent: the model may not return it.
EVENT_TYPE_COVERS = {
    "family_origin_event": "Parents' divorce, childhood family upheaval, non-birth family responsibility",
    "creative_work_published": "Book, album, film, patent, major artistic or media debut or breakthrough work",
    "sibling_event": "Sibling birth, death, or major joint milestone",
    "mother_loss_or_crisis": "Death or major crisis of the mother",
    "property_home_event": "Domestic relocation, buying or losing a home",
    "education_milestone": "University enrollment, graduation, doctorate",
    "child_birth": "Birth or adoption of a child",
    "child_loss": "Death of a child",
    "romance_affair": "Major romantic relationship start or notable affair (not a marriage)",
    "litigation_dispute": "Lawsuit, trial, indictment, impeachment",
    "competitive_victory": "Sports championship, Olympic medal, contest win (elections are career_milestone)",
    "health_illness": "Medical or mental-health diagnosis, acute or chronic illness onset",
    "marriage": "Marriage, civil union",
    "divorce_separation": "Divorce, annulment, legal separation",
    "spouse_loss": "Death of spouse or partner (not divorce)",
    "death_self": "The subject's own death",
    "accident_surgery_trauma": "Surgery, non-fatal accident, assault victimization",
    "inheritance_legacy": "Inheritance, bequest, sudden financial legacy",
    "scandal_disgrace": "Public scandal, exposure, sudden fall from grace",
    "crime_perpetration": "Committing a serious crime (homicide, assault, fraud offense)",
    "father_loss_or_crisis": "Death or major crisis of the father",
    "spiritual_religious_milestone": "Religious conversion, ordination, pilgrimage, initiation",
    "foreign_travel_study": "Long-distance journey, foreign fellowship, overseas expedition",
    "career_milestone": "New job or career, major project, promotion, elected or appointed to office, retirement (neutral)",
    "career_setback": "Fired, forced resignation, election defeat, demotion, business failure",
    "identity_name_change": "Royal or noble title, adoption of a stage name or pseudonym, major identity transition",
    "award_recognition": "Major prize, national honor, hall of fame",
    "financial_gain": "Major wealth gain, windfall, IPO, lucrative contract, asset sale",
    "partnership_alliance": "Joining an organization, academy, society, or group",
    "imprisonment_exile": "Arrest, conviction, imprisonment, political exile, asylum",
    "hospitalization": "Inpatient hospitalization, rehab, institutionalization",
    "foreign_settlement": "Permanent emigration, living abroad, foreign citizenship",
    "financial_loss": "Bankruptcy, major fraud loss, financial ruin",
}

# Month names and abbreviations (casefolded whole words) for en, fr, de, it, es,
# pt, nl, no, sv, pl and ru, including the inflected forms used in dates.
MONTH_NAMES = {
    1: "january jan janvier janv januar gennaio enero janeiro januari styczeń stycznia styczniu января январь январе",
    2: "february feb février fevrier févr februar febbraio febrero fevereiro februari luty lutego lutym февраля февраль феврале",
    3: "march mar mars märz marzo março maart mrt marzec marca marcu марта март марте",
    4: "april apr avril avr aprile abril kwiecień kwietnia kwietniu апреля апрель апреле",
    5: "may mai maggio mayo maio mei maj maja maju мая май мае",
    6: "june jun juin juni giugno junio junho czerwiec czerwca czerwcu июня июнь июне",
    7: "july jul juillet juil juli luglio julio julho lipiec lipca lipcu июля июль июле",
    8: "august aug août aout augusti agosto augustus sierpień sierpnia sierpniu августа август августе",
    9: "september sep sept septembre settembre septiembre setiembre setembro wrzesień września wrześniu сентября сентябрь сентябре",
    10: "october oct octobre oktober okt ottobre octubre outubro październik października październiku октября октябрь октябре",
    11: "november nov novembre noviembre novembro listopad listopada listopadzie ноября ноябрь ноябре",
    12: "december dec décembre decembre déc dezember dicembre diciembre dezembro desember grudzień grudnia grudniu декабря декабрь декабре",
}
MONTH_NAMES = {month: frozenset(names.split()) for month, names in MONTH_NAMES.items()}

# Stopwords stripped from entity keys before comparison. ASCII-folded forms only.
ENTITY_STOPWORDS = frozenset(
    # English
    "a an and of the to in for at on by with from as "
    # French, German, Italian, Spanish, Portuguese, Dutch
    "de du des la le les el los las il lo gli di da del della der die das den dem "
    "und et y e van von het en do dos au aux l d".split()
)

# Generic tokens that identify nothing on their own. Tuned on the manual audit
# of entity keys; extend it only with evidence from real merge conflicts.
GENERIC_ENTITY_TOKENS = frozenset(
    "award awards prize prizes medal medals order best member university college "
    "school institute academy society association honor honour honorary trophy cup "
    "championship championships title degree doctorate fellow fellowship grand cross "
    "knight commander officer class national international royal film album book "
    "novel single company".split()
)

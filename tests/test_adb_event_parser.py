import unittest

from astrosoft_dataset.enrichment.adb_event_parser import parse_event
from astrosoft_dataset.enrichment.schema import EVENT_TYPES


class AdbEventParserTests(unittest.TestCase):
    def test_label_mapping(self):
        cases = [
            ("Death by Disease", "death_self", "negative"),
            ("Death of Child", "child_loss", "negative"),
            ("Relationship : Marriage", "marriage", "positive"),
            ("Work : Published/ Exhibited/ Released", "creative_work_published", "positive"),
            ("Work : Retired", "career_milestone", "neutral"),
            ("Work : Fired/ Laid off", "career_setback", "negative"),
            ("Family : Adopted a child", "child_birth", "positive"),
            ("Mental Health : Depression", "health_illness", "negative"),
            ("Health : Accident (Non-fatal)", "accident_surgery_trauma", "negative"),
            ("Financial : Loss", "financial_loss", "negative"),
            ("Work : Fired/Laid off/Quit", "career_setback", "negative"),
            ("Work : Start Business", "career_milestone", "positive"),
            ("Work : Contracts, agreements", "career_milestone", "neutral"),
            ("Social : Secrets revealed", "scandal_disgrace", "negative"),
            ("Family : Parents divorced", "family_origin_event", "negative"),
            ("Family trauma", "family_origin_event", "negative"),
            ("Social : Begin Travel", "foreign_travel_study", "neutral"),
            ("Social : Acquired Citizenship", "foreign_settlement", "neutral"),
            ("Misc. : Changed Name", "identity_name_change", "neutral"),
            ("Misc. : Mystical Experience", "spiritual_religious_milestone", "positive"),
            ("Crime : Law suit", "litigation_dispute", "negative"),
            ("Crime : Sex Perpetration/Rape", "crime_perpetration", "negative"),
            ("Financial Crime Perpetration", "crime_perpetration", "negative"),
            ("Crime : Assault/ Battery Victimization", "accident_surgery_trauma", "negative"),
            ("Health : Acute illness", "health_illness", "negative"),
            ("Financial : Gain significant money", "financial_gain", "positive"),
            ("Financial : Bankruptcy", "financial_loss", "negative"),
            ("Financial : Inherited money", "inheritance_legacy", "positive"),
            ("Financial : Buy/Sell Property", "property_home_event", "neutral"),
            ("Social : Deinstitutionalized - prison, hospital", "unmapped", "neutral"),
            ("Something unfamiliar", "unmapped", "neutral"),
        ]
        for label, event_type, polarity in cases:
            with self.subTest(label=label):
                result = parse_event(f"{label} 12 March 1980")
                self.assertEqual(result["event_type"], event_type)
                self.assertEqual(result["polarity"], polarity)
                self.assertEqual(result["dedupe_family"], EVENT_TYPES[event_type])

    def test_normalization_and_evidence(self):
        raw = "Work : Prize\xa0 12 March 1980 at 14:30 (Nobel Prize) chart Placidus Equal_H."
        self.assertEqual(
            parse_event(raw),
            {
                "event_type": "award_recognition",
                "date": "1980-03-12",
                "date_precision": "day",
                "polarity": "positive",
                "summary": "Work : Prize (Nobel Prize)",
                "entity_key": "nobel prize",
                "sources": ["adb_events"],
                "confidence": 1.0,
                "evidence": [{"source": "adb_events", "raw_text": raw}],
                "dedupe_family": "award",
                "qa_flags": [],
            },
        )

    def test_date_precision_and_approximation(self):
        cases = [
            ("March 1980", "1980-03", "month", []),
            ("1980", "1980", "year", []),
            ("circa 1980–1985", "1980", "year", ["approximate_date"]),
            ("March 1950–1955", "1950-03", "month", ["approximate_date"]),
            ("12 March 1950–1955", "1950-03-12", "day", ["approximate_date"]),
            ("c. March 1980", "1980-03", "month", ["approximate_date"]),
            ("12 March 1980? 12:00 P.M.", "1980-03-12", "day", ["approximate_date"]),
        ]
        for token, event_date, precision, flags in cases:
            with self.subTest(token=token):
                result = parse_event(f"Work : Prize {token}")
                self.assertEqual(result["date"], event_date)
                self.assertEqual(result["date_precision"], precision)
                self.assertEqual(result["qa_flags"], flags)
                self.assertEqual(result["event_type"], "award_recognition")
                self.assertEqual(result["summary"], "Work : Prize")

    def test_time_and_place_after_the_date_are_not_part_of_the_label(self):
        cases = [
            ("Death, Cause unspecified  4 December 2008 at 11:59 PM in Los Angeles (Age 92) chart Placidus Equal_H.",
             "death_self", "Death, Cause unspecified (Age 92)"),
            ("Work : Prize  28 July 1996 at 12:00 noon in Atlanta, GA (Olympic Bronze Medal)",
             "award_recognition", "Work : Prize (Olympic Bronze Medal)"),
            ("Work : New Career  1980 at 12:00 midnight in Los Angeles, CA", "career_milestone", "Work : New Career"),
            ("Health : Accident (Non-fatal)  14 January 1995  in Sydney (hit in the face)",
             "accident_surgery_trauma", "Health : Accident (Non-fatal) (hit in the face)"),
            ("Relationship : Marriage  28 June 1923  in Amsterdam", "marriage", "Relationship : Marriage"),
            # Other trailing words still belong to the label.
            ("Work : Prize 1980 finalist", "unmapped", "Work : Prize finalist"),
        ]
        for raw, event_type, summary in cases:
            with self.subTest(raw=raw):
                result = parse_event(raw)
                self.assertEqual(result["event_type"], event_type)
                self.assertEqual(result["summary"], summary)

    def test_invalid_date_and_absent_date(self):
        for text in ("Work : Prize 31 February 1980", "Work : Prize 0 March 1980", "Work : Prize"):
            with self.subTest(text=text):
                self.assertIsNone(parse_event(text))

    def test_context_sensitive_labels(self):
        cases = [
            ("Family : Change in family responsibilities 1980 (birth of daughter)", "child_birth"),
            ("Family : Change in family responsibilities 1980 (caring for parents)", "family_origin_event"),
            ("Social : Institutionalized - prison, hospital 1980 (prison)", "imprisonment_exile"),
            ("Social : Institutionalized - prison, hospital 1980 (hospital)", "hospitalization"),
            ("Social : Institutionalized - prison, hospital 1980", "unmapped"),
            ("Social : Institutionalized - prison, hospital 1980 (Imprisoned by communists)", "imprisonment_exile"),
            ("Social : Institutionalized - prison, hospital 1980 (Prisoner of war)", "imprisonment_exile"),
            ("Social : Institutionalized - prison, hospital 1980 (Grini detention camp)", "imprisonment_exile"),
            ("Social : Institutionalized - prison, hospital 1980 (Entered rehab)", "hospitalization"),
            ("Social : Institutionalized - prison, hospital 1980 (Psychiatric clinic)", "hospitalization"),
            ("Social : Institutionalized - prison, hospital 1980 (Enters religious order)", "unmapped"),
        ]
        for text, event_type in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_event(text)["event_type"], event_type)

    def test_residence_requires_birth_place_and_destination_country(self):
        text = "Family : Change residence 1980 (moved to Montréal (Québec), Canada)"
        self.assertEqual(parse_event(text)["event_type"], "property_home_event")
        result = parse_event(text, birth_place="New York, USA")
        self.assertEqual(result["event_type"], "foreign_settlement")
        self.assertEqual(result["dedupe_family"], "residence")

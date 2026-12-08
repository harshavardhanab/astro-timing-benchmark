import unittest

from astrosoft_dataset.enrichment.wikidata_claims import extract_events, referenced_qids, related_qids, verify_identity


def snak(value):
    return {"snaktype": "value", "datavalue": {"value": value}}


def q(qid):
    return snak({"entity-type": "item", "id": qid})


def t(value, precision=11, julian=False):
    return snak({"time": f"+{value}T00:00:00Z", "precision": precision,
                 "calendarmodel": "http://www.wikidata.org/entity/" + ("Q1985786" if julian else "Q1985727")})


def claim(value, **qualifiers):
    return {"mainsnak": value, "qualifiers": {p: v if isinstance(v, list) else [v] for p, v in qualifiers.items()}}


def entity(**claims):
    return {"id": "Q1", "claims": {p: c if isinstance(c, list) else [c] for p, c in claims.items()}}


class ClaimsTests(unittest.TestCase):
    def extract(self, person, related=None, labels=None):
        return extract_events(person, labels or {}, birth_year=1900, related_entities=related)

    def test_precision_rank_and_calendar(self):
        person = entity(P166=[claim(q("Q10"), P585=t("1920-00-00", 9)),
                              claim(q("Q11"), P585=t("1922-02-00", 10, True)),
                              claim(q("Q12"), P585=t("1921-02-30")),
                              {**claim(q("Q13"), P585=t("1923-01-01")), "rank": "deprecated"}],
                        P570=[claim(t("1981-01-01")), {**claim(t("1982-03-04")), "rank": "preferred"}])
        events = self.extract(person, labels={"Q10": "Prize"})
        self.assertEqual([(e["date"], e["date_precision"]) for e in events], [("1920", "year"), ("1922-02", "month"), ("1982-03-04", "day")])
        self.assertEqual(events[1]["qa_flags"], ["julian_calendar"])
        self.assertEqual(events[0]["entity_key"], "prize")

    def test_marriage_and_related_spouse_evidence(self):
        spouse = entity(P570=claim(t("1950-01-01")))
        person = entity(P26=[claim(q("Q2"), P580=t("1920-01-01"), P582=t("1940-01-01"), P1534=q("Q93190")),
                             claim(q("Q3"), P580=t("1930-01-01"), P582=t("1950-01-01"), P1534=q("Q4"))])
        events = self.extract(person, {"Q2": spouse, "Q3": spouse})
        self.assertEqual([e["event_type"] for e in events].count("spouse_loss"), 1)
        self.assertEqual([e["event_type"] for e in events].count("divorce_separation"), 1)

    def test_widowhood_accepts_coarse_start_and_unqualified_end(self):
        spouse_death = entity(P570=claim(t("1940-08-15")))
        person = entity(P26=[
            claim(q("Q2"), P580=t("1940-00-00", 9), P582=t("1940-08-15")),
            claim(q("Q3"), P580=t("1940-01-01"), P582=t("1940-07-01"), P1534=q("Q93190")),
            claim(q("Q4"), P580=t("1940-09-01")),
        ])
        related = {qid: spouse_death for qid in ("Q2", "Q3", "Q4")}
        losses = [event for event in self.extract(person, related) if event["event_type"] == "spouse_loss"]
        self.assertEqual(len(losses), 1)
        self.assertEqual(losses[0]["date"], "1940-08-15")
        self.assertEqual(losses[0]["evidence"][0]["date_entity_id"], "Q2")

    def test_direct_events_use_cohort_birth_year_and_keep_posthumous_claims(self):
        person = entity(
            P569=claim(t("1899-01-01")),
            P570=claim(t("1980-12-01")),
            P140=claim(q("Q10"), P580=t("1900-00-00", 9)),
            P166=[
                claim(q("Q11"), P585=t("1899-12-31")),
                claim(q("Q12"), P585=t("1980-12-30")),
                claim(q("Q13"), P585=t("1981-01-01", julian=True)),
            ],
        )
        events = self.extract(person)
        self.assertEqual([event["date"] for event in events], ["1980-12-30", "1981-01-01", "1900", "1980-12-01"])
        self.assertEqual(events[0]["qa_flags"], [])
        self.assertCountEqual(events[1]["qa_flags"], ["julian_calendar", "posthumous"])
        self.assertEqual(events[2]["event_type"], "spiritual_religious_milestone")
        self.assertEqual(events[2]["polarity"], "positive")

    def test_office_terms_and_education(self):
        person = entity(P39=[claim(q("Q5"), P580=t("1920-01-01"), P582=t("1921-01-01")),
                             claim(q("Q5"), P580=t("1921-03-01"), P582=t("1922-01-01")),
                             claim(q("Q5"), P580=t("1923-01-01"))],
                        P69=[claim(q("Q6"), P580=t("1918-01-01")),
                             claim(q("Q6"), P582=t("1920-01-01"), P512=q("Q8")),
                             claim(q("Q6"), P582=t("1922-01-01"), P512=q("Q7"))])
        events = self.extract(person)
        self.assertEqual([e["date"] for e in events if e["event_type"] == "career_milestone"], ["1920-01-01", "1923-01-01"])
        self.assertEqual([e["date"] for e in events if e["event_type"] == "education_milestone"], ["1920-01-01", "1922-01-01"])

    def test_significant_events_require_a_curated_target_and_date(self):
        person = entity(P793=[
            claim(q("Q152074"), P585=t("1920-01-01")),
            claim(q("Q480498")),
            claim(q("Q999"), P585=t("1925-01-01")),
            claim(q("Q88178910"), P580=t("1930-01-01")),
        ])
        events = self.extract(person, labels={"Q152074": "bankruptcy"})
        self.assertEqual([e["event_type"] for e in events], ["financial_loss", "accident_surgery_trauma"])
        self.assertEqual(referenced_qids(person), {"Q152074", "Q88178910"})

    def test_julian_leap_day_keeps_source_date(self):
        person = entity(P570=claim(t("1900-02-29", julian=True)))
        event, = self.extract(person)
        self.assertEqual(event["date"], "1900-02-29")
        self.assertEqual(event["qa_flags"], ["julian_calendar"])

    def test_identity_checks_preferred_birth_and_deprecated_human(self):
        preferred = {**claim(t("1904-01-01")), "rank": "preferred"}
        person = entity(P31=claim(q("Q5")), P569=[claim(t("1900-01-01")), preferred])
        self.assertFalse(verify_identity(person, 1900))
        self.assertTrue(verify_identity(person, 1903))
        person["claims"]["P31"][0]["rank"] = "deprecated"
        self.assertFalse(verify_identity(person, 1903))

    def test_related_and_residence(self):
        person = entity(P19=claim(q("Q10")), P551=[claim(q("Q11"), P580=t("1920-01-01")), claim(q("Q12"), P580=t("1921-01-01"))],
                        P40=claim(q("Q13")), P570=claim(t("1980-01-01")))
        related = {"Q10": entity(P17=claim(q("Q100"))), "Q11": entity(P17=claim(q("Q101"))),
                   "Q13": entity(P569=claim(t("1981-01-01")))}
        events = self.extract(person, related)
        self.assertEqual([e["event_type"] for e in events], ["foreign_settlement", "property_home_event", "death_self"])
        self.assertEqual(related_qids(person), {"Q10", "Q11", "Q12", "Q13"})
        self.assertEqual(referenced_qids(person), {"Q11", "Q12", "Q13"})

    def test_residence_prefers_ranked_country_claims(self):
        birthplace = entity(P17=[
            claim(q("Q101")),
            {**claim(q("Q100")), "rank": "preferred"},
        ])
        residence = entity(P17=[
            claim(q("Q100")),
            {**claim(q("Q101")), "rank": "preferred"},
        ])
        person = entity(P19=claim(q("Q10")), P551=claim(q("Q11"), P580=t("1920-01-01")))
        event, = self.extract(person, {"Q10": birthplace, "Q11": residence})
        self.assertEqual(event["event_type"], "foreign_settlement")

    def test_conviction_and_competition_require_evidence(self):
        person = entity(P1399=claim(q("Q10"), P585=t("1930-01-01"), P1596=q("Q20")),
                        P1344=[claim(q("Q30"), P585=t("1930-01-01")), claim(q("Q31"), P585=t("1931-01-01"), P1352=snak({"amount": "+2"}))])
        events = self.extract(person, labels={"Q20": "imprisonment"})
        self.assertEqual([e["event_type"] for e in events], ["imprisonment_exile", "competitive_victory"])
        self.assertEqual(self.extract(person)[0]["event_type"], "litigation_dispute")


if __name__ == "__main__":
    unittest.main()

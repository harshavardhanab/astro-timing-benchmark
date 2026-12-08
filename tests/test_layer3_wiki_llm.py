import contextlib
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from astrosoft_dataset.enrichment import layer3_wiki_llm, wiki_text
from astrosoft_dataset.enrichment.layer3_guardrails import (
    _has_computed_cue,
    _norm_entity,
    _states_date,
    check_event,
    check_events,
    fold,
)
from astrosoft_dataset.enrichment.layer3_wiki_llm import build_requests, split_article
from astrosoft_dataset.enrichment.wiki_text import trim_article

ARTICLE = (
    "Andreas Aabel (21 February 1911 – 29 December 1948) was a Norwegian actor.\n\n\n"
    "== Personal life ==\n"
    "In 1936 he married Ellen Johanne Didriksen. Two years later their first son was born. "
    "Aabel died from a throat infection on 29 December 1948 in Oslo.\n\n\n"
    "== Filmography ==\n=== Film ===\n1934: Sangen om Rondane\n\n\n== References ==\n"
)
URL = "https://www.astro.com/astro-databank/Aabel,_Andreas"
PERSON = "adb_" + hashlib.sha1(URL.encode()).hexdigest()[:12]


def _event(**changes):
    return {
        "event_type": "marriage", "entity_key": "Ellen Johanne Didriksen", "date": "1936",
        "date_precision": "year", "polarity": "positive", "summary": "Married Ellen Johanne Didriksen",
        "quote": "In 1936 he married Ellen Johanne Didriksen.", "source_block": "wikipedia_article",
        "confidence": 0.95, **changes,
    }


DEATH = _event(
    event_type="death_self", entity_key=None, date="1948-12-29", date_precision="day",
    polarity="negative", summary="Died of a throat infection",
    quote="Aabel died from a throat infection on 29 December 1948 in Oslo.",
)


class TextTests(unittest.TestCase):
    def test_trim_drops_reference_sections_and_keeps_lists_of_works(self):
        text = trim_article(ARTICLE + "=== Citations ===\nSmith 1990\n== Legacy ==\nA street bears his name.")
        self.assertIn("== Personal life ==", text)
        self.assertIn("== Filmography ==\n=== Film ===\n1934: Sangen om Rondane", text)
        self.assertNotIn("References", text)
        self.assertNotIn("Smith 1990", text)
        self.assertTrue(text.endswith("== Legacy ==\nA street bears his name."))
        french = trim_article("== Biographie ==\nNé en 1950.\n== Notes et références ==\nx\n== Liens externes ==\ny")
        self.assertEqual(french, "== Biographie ==\nNé en 1950.")

    def test_split_keeps_sections_whole_and_loses_nothing(self):
        text = "intro\n== A ==\n" + "a" * 50 + "\n== B ==\n" + "b" * 50
        chunks = split_article(text, 70)
        self.assertEqual(chunks, ["intro\n== A ==\n" + "a" * 50, "== B ==\n" + "b" * 50])
        pieces = split_article("intro\n== A ==\none two three four five six", 12)
        self.assertEqual(pieces, ["intro", "== A ==", "one two", "three four", "five six"])
        self.assertEqual(split_article("x" * 25, 10), ["x" * 10, "x" * 10, "x" * 5])

    def test_long_articles_repeat_the_header_and_send_the_biography_once(self):
        subject = {
            "name": "Aabel, Andreas", "birthname": None, "gender": "M", "birth_date": "1911-02-21",
            "birth_place": "Oslo, Norway", "death_date": "1948-12-29",
            "wikipedia_lang": "en", "wikipedia_title": "Andreas Aabel",
        }
        article = "== A ==\n" + "a" * 50 + "\n== B ==\n" + "b" * 50
        first, second = build_requests(subject, "BIO", article, max_chars=60, chunk_chars=70)
        self.assertIn('part="1 of 2"', first)
        self.assertIn("<adb_biography>\nBIO\n</adb_biography>", first)
        self.assertIn("<adb_biography>\n\n</adb_biography>", second)
        self.assertIn("Died: 1948-12-29", second)
        self.assertEqual(len(build_requests(subject, "BIO", article, max_chars=500, chunk_chars=70)), 1)


class GuardrailTests(unittest.TestCase):
    blocks = {"adb_biography": "", "wikipedia_article": trim_article(ARTICLE)}

    life = (1911, 1948)

    def reason(self, **changes):
        return check_event(_event(**changes), self.blocks, self.life, [1948])[1]

    def test_worked_example_keeps_the_marriage_and_the_death(self):
        son = _event(
            event_type="child_birth", entity_key=None, date="1938", summary="First son born",
            quote="Two years later their first son was born.",
        )
        accepted, rejected, counts = check_events([_event(), son, DEATH, DEATH], self.blocks, self.life, [1948])
        self.assertEqual([event["event_type"] for event in accepted], ["marriage", "child_birth", "death_self"])
        self.assertEqual(accepted[0]["qa_flags"], [])
        self.assertEqual(accepted[0]["evidence"], [{
            "source": "wikipedia_llm", "quote": "In 1936 he married Ellen Johanne Didriksen.",
            "source_block": "wikipedia_article",
        }])
        self.assertEqual(accepted[0]["dedupe_family"], "marriage")
        self.assertEqual(accepted[1]["qa_flags"], ["computed_date"])
        self.assertEqual(counts, {"duplicate": 1})
        self.assertEqual(rejected, [{"reason": "duplicate", "event": DEATH}])

    def test_stated_year_with_computed_cue_promotes_to_computed(self):
        cue_quotes = [
            "Two years later their first son was born.",
            "The couple divorced two years later.",
            "After winning the Coppa Italia the following year",
            "In the same year she performed in Oslo.",
        ]
        plain_quote = "She is a graduate of Sciences Po and the Paris Law Faculty."
        blocks = {"adb_biography": "", "wikipedia_article": " ".join([*cue_quotes, plain_quote])}
        life = (1911, 1948)

        for quote in cue_quotes:
            with self.subTest(promoted=quote):
                event, reason = check_event(
                    _event(event_type="career_milestone", entity_key=None, date="1938", quote=quote),
                    blocks, life,
                )
                self.assertEqual(reason, "")
                self.assertEqual(event["qa_flags"], ["computed_date"])

        # Outside lifetime -> computed_out_of_range (below birth and above death).
        for out_date in ("1910", "1950"):
            with self.subTest(out_of_range=out_date):
                ev = _event(event_type="career_milestone", entity_key=None, date=out_date, quote=cue_quotes[0])
                self.assertEqual(check_event(ev, blocks, life)[1], "computed_out_of_range")

        # Sub-year precision with a cue does not promote.
        for precision, date in (("month", "1938-05"), ("day", "1938-05-01")):
            with self.subTest(precision=precision):
                ev = _event(
                    event_type="career_milestone", entity_key=None,
                    date=date, date_precision=precision, quote=cue_quotes[0],
                )
                self.assertEqual(check_event(ev, blocks, life)[1], "date_not_in_quote")

        # Approximate basis with a cue does not promote.
        approx = _event(
            event_type="career_milestone", entity_key=None,
            date="1938", date_basis="approximate", quote=cue_quotes[0],
        )
        self.assertEqual(check_event(approx, blocks, life)[1], "date_not_in_quote")

        # Stated year without a computed cue still rejects as date_not_in_quote.
        no_cue = _event(event_type="career_milestone", entity_key=None, date="1938", quote=plain_quote)
        self.assertEqual(check_event(no_cue, blocks, life)[1], "date_not_in_quote")

    def test_rejections(self):
        self.assertEqual(self.reason(event_type="unmapped"), "invalid_schema")
        self.assertEqual(self.reason(date="1936-02-30", date_precision="day"), "invalid_schema")
        self.assertEqual(self.reason(date="1936-05", date_precision="year"), "invalid_schema")
        self.assertEqual(self.reason(quote="In 1936 he married Ellen Didriksen."), "quote_not_found")
        self.assertEqual(self.reason(quote="In 1936"), "quote_not_found")
        self.assertEqual(self.reason(source_block="adb_biography"), "quote_not_found")
        self.assertEqual(self.reason(date="1936-06", date_precision="month"), "date_not_in_quote")
        self.assertEqual(self.reason(date_basis="guessed"), "invalid_schema")
        self.assertEqual(
            check_event({**DEATH, "date": "1948-12-28"}, self.blocks, self.life, [1948])[1], "date_not_in_quote"
        )
        self.assertEqual(check_event(DEATH, self.blocks, self.life, [1950])[1], "death_mismatch")
        # Sources can disagree on the death year; agreeing with one of them is enough.
        self.assertEqual(check_event(DEATH, self.blocks, self.life, [1950, 1949])[1], "")
        self.assertEqual(check_event(DEATH, self.blocks, self.life)[1], "")

    def test_calculated_approximate_and_doubtful_events_are_kept_with_a_flag(self):
        son = dict(
            event_type="child_birth", entity_key=None, summary="First son born",
            quote="Two years later their first son was born.", date_basis="computed",
        )
        event, reason = check_event(_event(date="1938", **son), self.blocks, self.life)
        self.assertEqual((reason, event["qa_flags"], event["date"]), ("", ["computed_date"], "1938"))
        self.assertEqual(self.reason(date="1950", **son), "computed_out_of_range")
        self.assertEqual(self.reason(date="1938-06", date_precision="month", **son), "invalid_schema")
        # An approximate year still has to be in the text.
        self.assertEqual(self.reason(date="1938", **{**son, "date_basis": "approximate"}), "date_not_in_quote")
        event, _ = check_event(_event(date_basis="approximate", confidence=0.4), self.blocks, self.life)
        self.assertEqual(event["qa_flags"], ["approximate_date", "low_confidence"])

    def test_duplicates_need_the_same_date_and_the_same_name_or_quote(self):
        blocks = {"adb_biography": "", "wikipedia_article": (
            "They have two children: a son born in January 2020 and a daughter born in August 2021. "
            "In 1990 he won a prize. In 1990 he won another prize."
        )}
        children = "They have two children: a son born in January 2020 and a daughter born in August 2021."
        child = dict(event_type="child_birth", date_precision="month", quote=children)
        prize = dict(event_type="award_recognition", date="1990", entity_key=None)
        events = [
            _event(date="2020-01", entity_key="son", **child),
            _event(date="2021-08", entity_key="daughter", **child),
            _event(quote="In 1990 he won a prize.", **prize),
            _event(quote="In 1990 he won another prize.", **prize),
            _event(date="2020-01", entity_key="Son", **{**child, "quote": "a son born in January 2020"}),
            # Matches only the rejected duplicate above, so it must be kept.
            _event(date="2020-01", entity_key=None, **{**child, "quote": "a son born in January 2020"}),
            # Two named events of one type and year, stated by one sentence.
            _event(quote="In 1990 he won a prize.", **{**prize, "entity_key": "Prize A"}),
            _event(quote="In 1990 he won a prize.", **{**prize, "entity_key": "Prize B"}),
            _event(quote="In 1990 he won another prize.", **{**prize, "entity_key": "prize a"}),
        ]
        accepted, rejected, counts = check_events(events, blocks, (1950, 2026))
        self.assertEqual(len(accepted), 7)
        self.assertEqual(counts, {"duplicate": 2})
        self.assertEqual([item["event"] for item in rejected], [events[4], events[8]])

    def test_a_repeated_quote_is_dated_by_any_of_its_occurrences(self):
        blocks = {"adb_biography": "", "wikipedia_article": (
            "He won the national title. He was a quiet man. Little else is known. "
            "The season of 1961 was his best. He won the national title."
        )}
        event = _event(event_type="competitive_victory", date="1961", quote="He won the national title.")
        self.assertEqual(check_event(event, blocks, (1930, 2000))[1], "")

    def test_abbreviations_do_not_end_a_sentence(self):
        blocks = {"adb_biography": "", "wikipedia_article": (
            "In 1950 he moved to St. Louis with Dr. Jones of the U.S. Army. There he married Ann Lee."
        )}
        event = _event(date="1950", quote="There he married Ann Lee.")
        self.assertEqual(check_event(event, blocks, (1920, 2000))[1], "")

    def test_quotes_match_across_typography_and_line_breaks(self):
        blocks = {"adb_biography": "", "wikipedia_article": "== Life ==\nShe wed “Jo” Roe – a painter –\nin May 1950."}
        quote = 'She wed "Jo" Roe - a painter - in May 1950.'
        event, reason = check_event(_event(date="1950-05", date_precision="month", quote=quote), blocks, (1900, 2000))
        self.assertEqual(reason, "")
        self.assertEqual(event["evidence"][0]["quote"], quote)

    def test_the_year_may_come_from_an_adjacent_sentence_only(self):
        blocks = {"adb_biography": "", "wikipedia_article": (
            "He moved to Paris in 1950. There he married Jeanne Dupont quietly. They had two children. "
            "He was later elected mayor of the town."
        )}
        near = _event(date="1950", quote="There he married Jeanne Dupont quietly.")
        far = _event(date="1950", quote="He was later elected mayor of the town.")
        self.assertEqual(check_event(near, blocks, (1900, 2000))[1], "")
        self.assertEqual(check_event(far, blocks, (1900, 2000))[1], "date_not_in_quote")

    def test_out_of_lifetime_rejects_pre_birth_and_post_death_stated_and_approximate_events(self):
        blocks = {"adb_biography": "", "wikipedia_article": (
            "In 1905 his parents moved to Oslo. In 1936 he married Ellen. "
            "In 1949 a memorial opened. Aabel died in 1949 according to one source, or 1950 in another."
        )}
        life = (1911, 1948)
        pre_birth = _event(event_type="property_home_event", entity_key=None, date="1905",
                           quote="In 1905 his parents moved to Oslo.")
        post_death = _event(event_type="award_recognition", entity_key=None, date="1949",
                            quote="In 1949 a memorial opened.")
        approx_post = _event(event_type="award_recognition", entity_key=None, date="1949",
                             date_basis="approximate", quote="In 1949 a memorial opened.")
        self.assertEqual(check_event(pre_birth, blocks, life)[1], "out_of_lifetime")
        self.assertEqual(check_event(post_death, blocks, life)[1], "out_of_lifetime")
        self.assertEqual(check_event(approx_post, blocks, life)[1], "out_of_lifetime")

        # death_self preserves +/-1 year tolerance above lifetime[1] when sources disagree.
        death_plus_one = _event(
            event_type="death_self", entity_key=None, date="1949", date_precision="year",
            polarity="negative", summary="Died",
            quote="Aabel died in 1949 according to one source, or 1950 in another.",
        )
        death_plus_two = _event(
            event_type="death_self", entity_key=None, date="1950", date_precision="year",
            polarity="negative", summary="Died",
            quote="Aabel died in 1949 according to one source, or 1950 in another.",
        )
        self.assertEqual(check_event(death_plus_one, blocks, life, [1948, 1949])[1], "")
        self.assertEqual(check_event(death_plus_two, blocks, life, [1948, 1949])[1], "out_of_lifetime")

    def test_computed_dates_require_explicit_age_or_offset_cue(self):
        positives = [
            "Two years later their first son was born.",
            "She was hired by Jimmy Dorsey when she was 14 years old.",
            "A year after Clunie's death in 1984, the family sold...",
            "At the age of three, Laforêt suffered a sexual trauma",
            "The couple divorced two years later.",
            "married to Swiss doctor Pierre Meyer in 1981 for a year.",
            "married Eric de Lavandeyra, a stockbroker, for two years.",
            "where her family moved when she was ten years old.",
            "switched to figure skating when she was seven years old",
            "until she was eleven that she began to take the sport seriously",
            "Deretter gikk hun to år på medielinjen ... etterfulgt av et tredje år",
            "began training with Inter Milan's first team at the age of only 15",
            "After winning the Coppa Italia the following year",
            "At the age of 18 years and 195 days",
            "promoted as head of the Berretti under-19 team ... one year later",
            "legally changed her first name to Agnès at age 18.",
            "Agnès Varda made a sequel two years later",
            "She was nominated two months later",
            "traveled with the company to the Brooklyn Academy of Music in New York that same year",
            "That year he also played Peregrine",
            "The day following Charleson's final Hamlet performance",
        ]
        negatives = [
            "She is a graduate of Sciences Po and the Paris Law Faculty.",
            "Après avoir passé son enfance dans sa commune natale, il début des études supérieures, qui sont toutefois interrompues par la Seconde Guerre mondiale.",
            'He only "barely graduated" from Woodford High, enlisting in the United States Navy in his senior year.',
            "He later lived in Everett and Seattle, Washington, where he waited tables at IHOP, before moving back home to Lexington, Kentucky.",
            "As a teenager, Hunt was diagnosed with hypopituitary dwarfism.",
            "Hunt attended the Interlochen Arts Academy and graduated from the Goodman School of Drama",
            "In February 2018, she and May were living apart and going through divorce proceedings. Cohen now works as an associate at Morgan Stanley.",
            "She was also Professor of Film at The European Graduate School.",
            "In his teens, he joined and performed with The Jasons, an Edinburgh amateur theatrical group.",
        ]
        for quote in positives:
            with self.subTest(positive=quote):
                self.assertTrue(_has_computed_cue(fold(quote)))
                blocks = {"adb_biography": "", "wikipedia_article": quote}
                ev = _event(event_type="career_milestone", entity_key=None, date="1975",
                            date_basis="computed", quote=quote)
                self.assertEqual(check_event(ev, blocks, (1950, 2000))[1], "")
        for quote in negatives:
            with self.subTest(negative=quote):
                self.assertFalse(_has_computed_cue(fold(quote)))
                blocks = {"adb_biography": "", "wikipedia_article": quote}
                ev = _event(event_type="career_milestone", entity_key=None, date="1975",
                            date_basis="computed", quote=quote)
                self.assertEqual(check_event(ev, blocks, (1950, 2000))[1], "computed_no_cue")

    def test_short_english_ages_and_multilingual_cues(self):
        positives = [
            "At 14, she ran away from home.",
            "He was just 14 when his father died.",
            "At five, she won her first recital.",
            "He began skiing at two and racing at ten.",
            "At 19, he wrote his first novel.",
            "She started her film career at 19.",
            "By age 16, he had published a paper.",
            "She turned 18 before moving to Paris.",
            "Ese mismo año se casó en Madrid.",
            "Seis años después publicó su primera novela.",
            "Un año más tarde ganó el premio.",
            "A los 18 años debutó en el teatro.",
            "Le mois suivant il est parti à Lyon.",
            "À l'âge de 17 ans il entra au conservatoire.",
            "Mit 18 Jahren zog er nach Berlin.",
            "Im selben Jahr erschien sein Buch.",
            "Zwei Jahre später heiratete sie.",
            "Dois anos depois voltou ao Brasil.",
            "Op 17-jarige leeftijd debuteerde zij.",
        ]
        non_age_negatives = [
            "The ceremony began at 5 pm in London.",
            "The train arrived at 10:00 in Berlin.",
            "Sales grew at 50% during the quarter.",
            "She competed at 100 meters in Oslo.",
        ]
        for quote in positives:
            with self.subTest(positive=quote):
                self.assertTrue(_has_computed_cue(fold(quote)))
                blocks = {"adb_biography": "", "wikipedia_article": quote}
                ev = _event(event_type="career_milestone", entity_key=None, date="1975",
                            date_basis="computed", quote=quote)
                self.assertEqual(check_event(ev, blocks, (1950, 2000))[1], "")
        for quote in non_age_negatives:
            with self.subTest(negative=quote):
                self.assertFalse(_has_computed_cue(fold(quote)))
                blocks = {"adb_biography": "", "wikipedia_article": quote}
                ev = _event(event_type="career_milestone", entity_key=None, date="1975",
                            date_basis="computed", quote=quote)
                self.assertEqual(check_event(ev, blocks, (1950, 2000))[1], "computed_no_cue")

    def test_computed_events_with_stated_dates_are_rescued_as_stated(self):
        cases = [
            ("In May 2018, Lords released their debut album.", "In May 2018, Lords released their debut album.", "2018", "year"),
            ("Later he started Shred Optics in 2006.", "he started Shred Optics in 2006.", "2006", "year"),
            ("Publicó su primer libro a finales de 2000.", "a finales de 2000.", "2000", "year"),
            (
                "In 2015 she enrolled. The next January 22, she graduated with the Class of 2016.",
                "The next January 22, she graduated",
                "2016-01-22",
                "day",
            ),
        ]
        for article, quote, date, precision in cases:
            with self.subTest(quote=quote, date=date):
                blocks = {"adb_biography": "", "wikipedia_article": article}
                ev = _event(
                    event_type="career_milestone", entity_key=None,
                    date=date, date_precision=precision, date_basis="computed", quote=quote,
                )
                accepted, reason = check_event(ev, blocks, (1990, 2025))
                self.assertEqual(reason, "")
                self.assertEqual(accepted["qa_flags"], [])

        pre_birth = _event(
            event_type="property_home_event", entity_key=None,
            date="1905", date_precision="year", date_basis="computed",
            quote="In 1905 his family moved to Oslo.",
        )
        blocks = {"adb_biography": "", "wikipedia_article": "In 1905 his family moved to Oslo."}
        self.assertEqual(check_event(pre_birth, blocks, (1950, 2025))[1], "out_of_lifetime")

    def test_computed_subyear_precision_requires_month_day_or_subyear_offset(self):
        valid = [
            ("That August, she won the championship.", "1984-08", "month"),
            ("On July 10, he signed the contract.", "1986-07-10", "day"),
            ("In December of that year, she moved.", "1976-12", "month"),
            ("En mayo de ese año publicó su disco.", "2011-05", "month"),
            ("Le mois suivant il signa le contrat.", "2018-10", "month"),
            ("Two days after her 18th birthday she debuted.", "1986-05-09", "day"),
        ]
        for quote, date, precision in valid:
            with self.subTest(quote=quote, date=date):
                blocks = {"adb_biography": "", "wikipedia_article": quote}
                ev = _event(
                    event_type="career_milestone", entity_key=None,
                    date=date, date_precision=precision, date_basis="computed", quote=quote,
                )
                accepted, reason = check_event(ev, blocks, (1950, 2025))
                self.assertEqual(reason, "")
                self.assertEqual(accepted["qa_flags"], ["computed_date"])

        invalid = [
            ("Two years later their first son was born.", "1938-06", "month", (1911, 1948)),
            ("That August, she won the championship.", "1984-08-15", "day", (1950, 2025)),
        ]
        for quote, date, precision, life in invalid:
            with self.subTest(invalid_quote=quote, date=date):
                blocks = {"adb_biography": "", "wikipedia_article": quote}
                ev = _event(
                    event_type="career_milestone", entity_key=None,
                    date=date, date_precision=precision, date_basis="computed", quote=quote,
                )
                self.assertEqual(check_event(ev, blocks, life)[1], "invalid_schema")

        out_of_range = _event(
            event_type="career_milestone", entity_key=None,
            date="1940-08", date_precision="month", date_basis="computed",
            quote="That August, she won the championship.",
        )
        blocks = {"adb_biography": "", "wikipedia_article": "That August, she won the championship."}
        self.assertEqual(check_event(out_of_range, blocks, (1950, 2025))[1], "computed_out_of_range")

    def test_states_date_matches_season_ranges(self):
        self.assertTrue(_states_date(fold("He played in the 1988–89 season."), "1989"))
        self.assertTrue(_states_date(fold("During 1988/89 he scored 20 goals."), "1989"))
        self.assertTrue(_states_date(fold("In 1990-91 they won the title."), "1991"))
        self.assertTrue(_states_date(fold("The 1999-00 campaign ended in May."), "2000"))
        self.assertTrue(_states_date(fold("In May of the 1988-89 season."), "1989-05"))
        self.assertFalse(_states_date(fold("Active during 1942-57."), "1957"))
        self.assertFalse(_states_date(fold("In 1988-89 they won."), "1989-05"))

    def test_dedup_folds_accents_refines_prefix_dates_and_unifies_death_self(self):
        self.assertEqual(_norm_entity("Que calor la vida"), _norm_entity("Qué Calor la Vida"))
        self.assertEqual(_norm_entity("Varda by Agnès"), _norm_entity("Varda by Agnes"))

        blocks = {"adb_biography": "", "wikipedia_article": (
            "In 2017 she released Qué Calor la Vida, on 11 November 2017. "
            "In 2020 he released Beta in January 2020 and Beta again in August 2020. "
            "In 2026 she debuted Varda by Agnès on 13 March 2026. "
            "He died in 1990, specifically on 6 January 1990."
        )}
        q_2017 = "In 2017 she released Qué Calor la Vida, on 11 November 2017."
        q_2020 = "In 2020 he released Beta in January 2020 and Beta again in August 2020."
        q_2026 = "In 2026 she debuted Varda by Agnès on 13 March 2026."
        q_death = "He died in 1990, specifically on 6 January 1990."

        r_year = _event(event_type="creative_work_published", entity_key="Que calor la vida",
                        date="2017", date_precision="year", quote=q_2017)
        r_day = _event(event_type="creative_work_published", entity_key="Qué Calor la Vida",
                       date="2017-11-11", date_precision="day", quote=q_2017)
        r_jan = _event(event_type="creative_work_published", entity_key="Beta",
                       date="2020-01", date_precision="month", quote=q_2020)
        r_aug = _event(event_type="creative_work_published", entity_key="Beta",
                       date="2020-08", date_precision="month", quote=q_2020)
        r_2026_day = _event(event_type="creative_work_published", entity_key="Varda by Agnès",
                            date="2026-03-13", date_precision="day", quote=q_2026)
        r_2026_year = _event(event_type="creative_work_published", entity_key="Varda by Agnes",
                             date="2026", date_precision="year", quote=q_2026)
        d_year = _event(event_type="death_self", entity_key=None, date="1990", date_precision="year",
                        polarity="negative", summary="Died", quote=q_death)
        d_day = _event(event_type="death_self", entity_key=None, date="1990-01-06", date_precision="day",
                       polarity="negative", summary="Died", quote=q_death)

        raw_events = [r_year, r_day, r_jan, r_aug, r_2026_day, r_2026_year, d_year, d_day]
        accepted, rejected, counts = check_events(raw_events, blocks, (1920, 2026), [1990])
        self.assertEqual([e["date"] for e in accepted], ["2017-11-11", "2020-01", "2020-08", "2026-03-13", "1990-01-06"])
        self.assertEqual(counts, {"duplicate": 3})
        self.assertEqual(rejected, [
            {"reason": "duplicate", "event": r_year},
            {"reason": "duplicate", "event": r_2026_year},
            {"reason": "duplicate", "event": d_year},
        ])


class PipelineTests(unittest.TestCase):
    def run_cli(self, *argv):
        output = io.StringIO()
        with patch.object(sys, "argv", ["astrosoft-enrich-wiki-llm", *map(str, argv)]), \
                contextlib.redirect_stdout(output):
            layer3_wiki_llm.main()
        return json.loads(output.getvalue())

    def test_prepare_then_ingest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def write(name, rows):
                (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                return root / name

            def person(person_id, url):
                return {
                    "person_id": person_id, "adb_url": url, "name": "Aabel, Andreas", "gender": "M",
                    "rodden_rating": "AA", "birth": {"local_date": "1911-02-21", "place_text": "Oslo, Norway"},
                }

            cohort = write("cohort.jsonl", [person(PERSON, URL), person("adb_other", "x"), person("adb_bare", "y")])
            raw = write("raw.jsonl", [{"url": URL, "biography": "Norwegian actor.", "birthname": None}])
            layer2 = write("layer2.jsonl", [
                {"person_id": PERSON, "status": "ok", "wikipedia_en_url": "https://en.wikipedia.org/wiki/Andreas_Aabel",
                 "events": [{"event_type": "death_self", "date": "1948"}]},
                {"person_id": "adb_other", "status": "identity_mismatch",
                 "wikipedia_url": "https://en.wikipedia.org/wiki/Someone_Else", "events": []},
            ])
            work = root / "work"
            prepare = (
                "prepare", "--cohort", cohort, "--raw", raw, "--wikidata", layer2, "--workdir", work,
                "--cache", root / "text.sqlite", "--limit", 2, "--delay", 0, "--model", "test-model",
            )
            page = {"query": {"pages": [{"title": "Andreas Aabel", "extract": ARTICLE}]}}
            with patch.object(wiki_text, "http_get_json", return_value=page) as get:
                counts = self.run_cli(*prepare)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(
                counts, {"batches": 1, "pages_fetched": 1, "pending_requests": 1, "pending_reviews": 0,
                         "requests": 1, "review_batches": 0, "selected": 2, "skipped_no_text": 1},
            )
            (request_id,) = json.loads((work / "batches" / "batch_0001.json").read_text())
            request = (work / "requests" / f"{request_id}.txt").read_text(encoding="utf-8")
            self.assertIn("Died: 1948\n", request)
            self.assertIn('<wikipedia_article lang="en" title="Andreas Aabel" part="1 of 1">', request)
            self.assertIn("- marriage: Marriage, civil union", (work / "system_prompt.md").read_text())

            ingest = ("ingest", "--cohort", cohort, "--workdir", work, "--output", root / "layer3.jsonl")
            self.assertEqual(self.run_cli(*ingest), {"failed": 1, "not_selected": 1, "skipped_no_text": 1})

            wrong = _event(quote="In 1937 he married Ellen Johanne Didriksen.")
            (work / "responses" / f"{request_id}.json").write_text(
                "```json\n" + json.dumps({"events": [_event(), wrong]}) + "\n```"
            )
            self.assertEqual(self.run_cli(*ingest), {
                "events": 1, "extracted": 2, "not_selected": 1, "ok": 1, "reviewed": 0,
                "rejected_quote_not_found": 1, "skipped_no_text": 1,
            })

            # The answered request goes to a second reader, who adds what was missed.
            with patch.object(wiki_text, "http_get_json", side_effect=AssertionError):
                counts = self.run_cli(*prepare)
            self.assertEqual(
                (counts["pending_requests"], counts["batches"], counts["pending_reviews"], counts["review_batches"]),
                (0, 0, 1, 1),
            )
            ((review,),) = [json.loads((work / "batches" / "review_0001.json").read_text())]
            self.assertEqual(review["request"], request_id)
            review_id = review["review"]
            self.assertFalse((work / "batches" / "batch_0001.json").exists())
            self.assertIn("second reader", (work / "review_prompt.md").read_text())
            (work / "reviews" / f"{review_id}.json").write_text(json.dumps({"events": [_event(), DEATH]}))
            self.assertEqual(self.run_cli(*ingest), {
                "events": 2, "extracted": 4, "not_selected": 1, "ok": 1, "reviewed": 1,
                "rejected_duplicate": 1, "rejected_quote_not_found": 1, "skipped_no_text": 1,
            })
            rows = [json.loads(line) for line in (root / "layer3.jsonl").read_text().splitlines()]
            self.assertEqual([row["status"] for row in rows], ["ok", "skipped_no_text", "not_selected"])
            self.assertEqual(rows[0]["rejected"], {"duplicate": 1, "quote_not_found": 1})
            self.assertEqual((rows[0]["model"], rows[0]["prompt_version"], rows[0]["reviewed"]),
                             ("test-model", "l3-v2", True))
            self.assertEqual([event["date"] for event in rows[0]["events"]], ["1936", "1948-12-29"])
            rejected = [json.loads(line) for line in (root / "layer3_rejected.jsonl").read_text().splitlines()]
            self.assertEqual(rejected, [
                {"person_id": PERSON, "reason": "quote_not_found", "event": wrong},
                {"person_id": PERSON, "reason": "duplicate", "event": _event()},
            ])

            # With every request answered and reviewed, nothing is left to batch.
            with patch.object(wiki_text, "http_get_json", side_effect=AssertionError):
                counts = self.run_cli(*prepare)
            self.assertEqual((counts["pending_requests"], counts["pending_reviews"]), (0, 0))
            self.assertEqual(list((work / "batches").iterdir()), [])


    def test_bad_arguments_and_failed_fetches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            person = {
                "person_id": PERSON, "adb_url": URL, "name": "Aabel, Andreas", "gender": "M",
                "rodden_rating": "AA", "birth": {"local_date": "1911-02-21", "place_text": "Oslo, Norway"},
            }
            cohort, raw, layer2 = root / "cohort.jsonl", root / "raw.jsonl", root / "layer2.jsonl"
            cohort.write_text(json.dumps(person) + "\n")
            raw.write_text(json.dumps({"url": URL, "biography": "Norwegian actor. " * 20}) + "\n")
            layer2.write_text(json.dumps({
                "person_id": PERSON, "status": "ok", "wikipedia_url": "https://no.wikipedia.org/wiki/Andreas_Aabel",
            }) + "\n")
            work = root / "work"
            prepare = ["prepare", "--cohort", cohort, "--raw", raw, "--wikidata", layer2, "--workdir", work,
                       "--cache", root / "text.sqlite", "--delay", 0]

            def fails(*argv):
                errors = io.StringIO()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(errors):
                    self.run_cli(*argv)
                return errors.getvalue()

            self.assertIn("limit must be positive", fails(*prepare, "--limit", -1))
            self.assertIn("must be different files", fails(*prepare[:-4], "--cache", raw, "--delay", 0))
            with patch.object(wiki_text, "http_get_json", side_effect=RuntimeError("HTTP 404")):
                counts = self.run_cli(*prepare)
            self.assertEqual((counts["fetch_failed"], counts.get("requests"), counts["pages_fetched"]), (1, None, 0))
            ingest = ["ingest", "--cohort", cohort, "--workdir", work, "--output", root / "layer3.jsonl"]
            self.assertIn("must be different files", fails(*ingest, "--rejected", root / "layer3.jsonl"))
            self.assertIn("must be different files", fails(*ingest[:-1], cohort))
            self.assertEqual(self.run_cli(*ingest), {"failed": 1})
            row = json.loads((root / "layer3.jsonl").read_text())
            self.assertEqual((row["status"], row["error"]), ("failed", "wikipedia_fetch"))

            # The failed page was not cached, so the next run fetches it and writes the request.
            page = {"query": {"pages": [{"title": "Andreas Aabel", "extract": ARTICLE}]}}
            with patch.object(wiki_text, "http_get_json", return_value=page):
                counts = self.run_cli(*prepare)
            self.assertEqual((counts["pages_fetched"], counts["requests"]), (1, 1))
            (request_id,) = json.loads((work / "batches" / "batch_0001.json").read_text())
            (work / "responses" / f"{request_id}.json").write_bytes(b"\xff\xfe not text")
            row = json.loads((root / "layer3.jsonl").read_text()) if self.run_cli(*ingest) else None
            self.assertEqual((row["status"], row["error"]), ("failed", "invalid_json"))


    def test_api_run_answers_reviews_and_splits_truncated_answers(self):
        from astrosoft_dataset.enrichment import layer3_api

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            person = {
                "person_id": PERSON, "adb_url": URL, "name": "Aabel, Andreas", "gender": "M",
                "rodden_rating": "AA", "birth": {"local_date": "1911-02-21", "place_text": "Oslo, Norway"},
            }
            cohort, raw, layer2 = root / "cohort.jsonl", root / "raw.jsonl", root / "layer2.jsonl"
            cohort.write_text(json.dumps(person) + "\n")
            raw.write_text(json.dumps({"url": URL, "biography": "Norwegian actor."}) + "\n")
            layer2.write_text(json.dumps({
                "person_id": PERSON, "status": "ok", "wikipedia_en_url": "https://en.wikipedia.org/wiki/Andreas_Aabel",
            }) + "\n")
            work = root / "work"
            page = {"query": {"pages": [{"title": "Andreas Aabel", "extract": ARTICLE}]}}
            with patch.object(wiki_text, "http_get_json", return_value=page):
                self.run_cli("prepare", "--cohort", cohort, "--raw", raw, "--wikidata", layer2, "--workdir", work,
                             "--cache", root / "text.sqlite", "--delay", 0, "--model", "vendor/model")
            sent = []

            def post(url, key, body, timeout):
                system, user = (message["content"] for message in body["messages"])
                sent.append((url, key, body["model"], body["temperature"], body.get("response_format"), user))
                self.assertEqual(body["reasoning_effort"], "off")
                usage = {"prompt_tokens": 100, "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 4}}
                if "<first_answer>" in user:
                    self.assertIn("second reader", system)
                    self.assertIn('"quote": "In 1936 he married Ellen Johanne Didriksen."', user)
                    events, finish = [DEATH], "stop"
                elif 'part="1 of 1">\nAndreas Aabel (21' in user and "== Filmography ==" in user:
                    events, finish = [], "length"  # the whole article: too much to answer at once
                else:
                    events, finish = ([_event()] if "In 1936" in user else []), "stop"
                content = json.dumps({"events": events})[: None if finish == "stop" else 5]
                return {"choices": [{"message": {"content": content}, "finish_reason": finish}], "usage": usage}

            run = ("run", "--workdir", work, "--base-url", "https://api.example/v1/", "--api-key-env", "TEST_KEY",
                   "--reasoning-effort", "off")
            with patch.object(layer3_api, "post_json", side_effect=post), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(io.StringIO()):
                counts = self.run_cli(*run)
                self.assertEqual(self.run_cli(*run), {})  # everything is answered: no further calls
            self.assertEqual(counts, {
                "answered": 1, "reviewed": 1, "split_requests": 1, "calls": 5,
                "input_tokens": 500, "output_tokens": 50, "reasoning_tokens": 20,
            })
            # Every API response is kept as it came, cut-off attempts and split pieces included.
            (request_id,) = [path.stem for path in (work / "responses").iterdir()]
            raw = [json.loads(line) for line in (work / "raw" / "responses" / f"{request_id}.jsonl").read_text().splitlines()]
            self.assertEqual([line["response"]["choices"][0]["finish_reason"] for line in raw], ["length"] + ["stop"] * 3)
            self.assertEqual(raw[0]["request_chars"], len((work / "requests" / f"{request_id}.txt").read_text()))
            self.assertLess(raw[1]["request_chars"], raw[0]["request_chars"])
            self.assertEqual(raw[0]["response"]["usage"]["completion_tokens_details"], {"reasoning_tokens": 4})
            self.assertEqual(len(list((work / "raw" / "reviews").iterdir())), 1)
            # The whole request and its first piece carry the biography; the later pieces do not.
            first_pass = [call[5] for call in sent if "<first_answer>" not in call[5]]
            self.assertEqual(["Norwegian actor." in user for user in first_pass], [True, True, False, False])
            self.assertEqual(
                sent[0][:5], ("https://api.example/v1/chat/completions", "secret", "vendor/model", 0.0,
                              {"type": "json_object"}),
            )
            counts = self.run_cli("ingest", "--cohort", cohort, "--workdir", work, "--output", root / "layer3.jsonl")
            self.assertEqual(counts, {
                "events": 2, "extracted": 2, "ok": 1, "reviewed": 1,
                "input_tokens": 500, "output_tokens": 50, "reasoning_tokens": 20,
            })
            row = json.loads((root / "layer3.jsonl").read_text())
            self.assertEqual(row["usage"], {"input_tokens": 500, "output_tokens": 50, "reasoning_tokens": 20})
            self.assertEqual([event["event_type"] for event in row["events"]], ["marriage", "death_self"])

            with patch.dict("os.environ", {}, clear=True), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()) as errors:
                self.run_cli(*run)
            self.assertIn("TEST_KEY holds no API key", errors.getvalue())

    def test_api_run_no_raw_keeps_no_raw_responses(self):
        from astrosoft_dataset.enrichment import layer3_api

        with tempfile.TemporaryDirectory() as folder:
            _, work = self._prepare_bio_cohort(Path(folder), 1)
            answer = {"choices": [{"message": {"content": '{"events": []}'}, "finish_reason": "stop"}], "usage": {}}
            with patch.object(layer3_api, "post_json", return_value=answer), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(io.StringIO()):
                counts = self.run_cli("run", "--workdir", work, "--base-url", "https://api.example/v1",
                                      "--api-key-env", "TEST_KEY", "--no-raw")
            self.assertEqual((counts["answered"], counts["reviewed"]), (1, 1))
            self.assertFalse((work / "raw").exists())

    def _prepare_bio_cohort(self, root: Path, count: int) -> tuple[Path, Path]:
        cohort, raw, layer2 = root / "cohort.jsonl", root / "raw.jsonl", root / "layer2.jsonl"
        bio = (
            "In 1936 he married Ellen Johanne Didriksen. "
            "Two years later their first son was born in Norway. "
            "He continued acting on stage and in film throughout the following decades, "
            "appearing in numerous productions in Oslo and Bergen until 1948."
        )
        cohort_rows, raw_rows = [], []
        for idx in range(count):
            url = f"{URL}_{idx}"
            pid = "adb_" + hashlib.sha1(url.encode()).hexdigest()[:12]
            cohort_rows.append(json.dumps({
                "person_id": pid, "adb_url": url, "name": f"Person {idx}", "gender": "M",
                "rodden_rating": "AA", "birth": {"local_date": "1911-02-21", "place_text": "Oslo, Norway"},
            }))
            raw_rows.append(json.dumps({"url": url, "biography": bio}))
        cohort.write_text("\n".join(cohort_rows) + "\n", encoding="utf-8")
        raw.write_text("\n".join(raw_rows) + "\n", encoding="utf-8")
        layer2.write_text("", encoding="utf-8")
        work = root / "work"
        self.run_cli("prepare", "--cohort", cohort, "--raw", raw, "--wikidata", layer2, "--workdir", work,
                     "--cache", root / "text.sqlite", "--delay", 0, "--model", "vendor/model")
        return cohort, work

    def test_api_run_captures_cached_tokens_and_ingest_propagates_usage(self):
        from astrosoft_dataset.enrichment import layer3_api

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cohort, work = self._prepare_bio_cohort(root, 1)

            def post(url, key, body, timeout):
                user = body["messages"][1]["content"]
                if "<first_answer>" in user:
                    usage = {
                        "prompt_tokens": 120,
                        "completion_tokens": 15,
                        "prompt_tokens_details": {"cached_tokens": None},
                        "prompt_cache_hit_tokens": 45,
                        "completion_tokens_details": {"reasoning_tokens": 7},
                    }
                    events = []
                else:
                    usage = {
                        "prompt_tokens": 80,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 30},
                        "completion_tokens_details": {"reasoning_tokens": None},
                    }
                    events = [_event(source_block="adb_biography")]
                return {"choices": [{"message": {"content": json.dumps({"events": events})}, "finish_reason": "stop"}],
                        "usage": usage}

            stderr = io.StringIO()
            with patch.object(layer3_api, "post_json", side_effect=post), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(stderr):
                counts = self.run_cli("run", "--workdir", work, "--base-url", "https://api.example/v1",
                                      "--api-key-env", "TEST_KEY", "--concurrency", 1)
            self.assertEqual(counts, {
                "answered": 1, "reviewed": 1, "calls": 2,
                "input_tokens": 200, "output_tokens": 20, "cached_tokens": 75, "reasoning_tokens": 7,
            })
            self.assertIn("cached 30", stderr.getvalue())
            self.assertIn("cached 75 reasoning 7", stderr.getvalue())

            ingest_counts = self.run_cli("ingest", "--cohort", cohort, "--workdir", work,
                                         "--output", root / "layer3.jsonl")
            self.assertEqual(ingest_counts, {
                "events": 1, "extracted": 1, "ok": 1, "reviewed": 1,
                "input_tokens": 200, "output_tokens": 20, "cached_tokens": 75, "reasoning_tokens": 7,
            })
            row = json.loads((root / "layer3.jsonl").read_text())
            self.assertEqual(row["usage"], {
                "input_tokens": 200, "output_tokens": 20, "cached_tokens": 75, "reasoning_tokens": 7,
            })

    def test_api_run_rate_limit_circuit_breaker_stops_early_and_resets(self):
        from astrosoft_dataset.enrichment import layer3_api

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "trip").mkdir()
            _, work = self._prepare_bio_cohort(root / "trip", 20)
            lock = threading.Lock()
            calls = 0

            def always_limited(url, key, body, timeout):
                nonlocal calls
                with lock:
                    calls += 1
                    status = 429 if calls % 2 else 402
                raise layer3_api.ApiError(status, "quota exceeded")

            stderr = io.StringIO()
            with patch.object(layer3_api, "post_json", side_effect=always_limited), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(stderr):
                counts = self.run_cli("run", "--workdir", work, "--base-url", "https://api.example/v1",
                                      "--api-key-env", "TEST_KEY", "--concurrency", 2, "--retries", 0)
            self.assertEqual(counts["stopped_rate_limit"], 1)
            self.assertGreaterEqual(calls, 5)
            self.assertLessEqual(calls, 6)
            self.assertEqual(counts["failed"], counts["failed_http_429"] + counts["failed_http_402"])
            self.assertIn("stopped early", stderr.getvalue())
            self.assertIn("resume", stderr.getvalue())
            self.assertEqual(list((work / "reviews").iterdir()), [])

            # A success resets the consecutive counter; tripping after a success keeps completed files on disk.
            (root / "reset").mkdir()
            _, work_reset = self._prepare_bio_cohort(root / "reset", 9)
            seq = 0

            def reset_then_succeed(url, key, body, timeout):
                nonlocal seq
                seq += 1
                if "<first_answer>" in body["messages"][1]["content"]:
                    return {"choices": [{"message": {"content": '{"events": []}'}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
                if seq <= 4:
                    raise layer3_api.ApiError(429, "slow down")
                if seq == 5:
                    return {"choices": [{"message": {"content": '{"events": []}'}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
                raise layer3_api.ApiError(402, "quota")

            with patch.object(layer3_api, "post_json", side_effect=reset_then_succeed), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(io.StringIO()):
                counts = self.run_cli("run", "--workdir", work_reset, "--base-url", "https://api.example/v1",
                                      "--api-key-env", "TEST_KEY", "--concurrency", 1, "--retries", 0)
            self.assertEqual(counts.get("stopped_rate_limit", 0), 0)
            self.assertEqual((counts["answered"], counts["reviewed"], counts["failed"]), (1, 1, 8))
            self.assertEqual((counts["failed_http_429"], counts["failed_http_402"]), (4, 4))

            # Tripping after 1 completed response preserves the disk file and skips the review pass.
            (root / "partial").mkdir()
            _, work_partial = self._prepare_bio_cohort(root / "partial", 8)
            pseq = 0

            def one_ok_then_limit(url, key, body, timeout):
                nonlocal pseq
                pseq += 1
                if pseq == 1:
                    return {"choices": [{"message": {"content": '{"events": []}'}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
                raise layer3_api.ApiError(429, "limit")

            with patch.object(layer3_api, "post_json", side_effect=one_ok_then_limit), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(io.StringIO()):
                counts = self.run_cli("run", "--workdir", work_partial, "--base-url", "https://api.example/v1",
                                      "--api-key-env", "TEST_KEY", "--concurrency", 1, "--retries", 0)
            self.assertEqual(pseq, 6)
            self.assertEqual((counts["answered"], counts["stopped_rate_limit"], counts["failed_http_429"]), (1, 1, 5))
            self.assertNotIn("reviewed", counts)
            self.assertEqual(len(list((work_partial / "responses").iterdir())), 1)
            self.assertEqual(list((work_partial / "reviews").iterdir()), [])

    def test_api_run_fatal_auth_error_stops_immediately(self):
        from astrosoft_dataset.enrichment import layer3_api

        for status in (401, 403):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, work = self._prepare_bio_cohort(root, 10)
                lock = threading.Lock()
                calls = 0

                def auth_error(url, key, body, timeout):
                    nonlocal calls
                    with lock:
                        calls += 1
                    raise layer3_api.ApiError(status, "unauthorized")

                errors = io.StringIO()
                with patch.object(layer3_api, "post_json", side_effect=auth_error), \
                        patch.dict("os.environ", {"TEST_KEY": "secret"}), \
                        self.assertRaises(SystemExit), contextlib.redirect_stderr(errors):
                    self.run_cli("run", "--workdir", work, "--base-url", "https://api.example/v1",
                                 "--api-key-env", "TEST_KEY", "--concurrency", 2, "--retries", 3)
                self.assertLessEqual(calls, 2)
                self.assertIn(f"HTTP {status}", errors.getvalue())

    def test_api_run_split_blocked_second_half_preserves_usage(self):
        from astrosoft_dataset.enrichment import layer3_api

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            person = {
                "person_id": PERSON, "adb_url": URL, "name": "Aabel, Andreas", "gender": "M",
                "rodden_rating": "AA", "birth": {"local_date": "1911-02-21", "place_text": "Oslo, Norway"},
            }
            cohort, raw, layer2 = root / "cohort.jsonl", root / "raw.jsonl", root / "layer2.jsonl"
            cohort.write_text(json.dumps(person) + "\n")
            raw.write_text(json.dumps({"url": URL, "biography": "Norwegian actor."}) + "\n")
            layer2.write_text(json.dumps({
                "person_id": PERSON, "status": "ok", "wikipedia_en_url": "https://en.wikipedia.org/wiki/Andreas_Aabel",
            }) + "\n")
            work = root / "work"
            page = {"query": {"pages": [{"title": "Andreas Aabel", "extract": ARTICLE}]}}
            with patch.object(wiki_text, "http_get_json", return_value=page):
                self.run_cli("prepare", "--cohort", cohort, "--raw", raw, "--wikidata", layer2, "--workdir", work,
                             "--cache", root / "text.sqlite", "--delay", 0, "--model", "vendor/model")

            def post(url, key, body, timeout):
                user = body["messages"][1]["content"]
                if 'part="1 of 1">\nAndreas Aabel (21' in user and "== Filmography ==" in user:
                    return {
                        "choices": [{"message": {"content": '{"eve'}, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                                  "prompt_tokens_details": {"cached_tokens": 20}},
                    }
                if "Norwegian actor." in user:
                    return {
                        "choices": [{"message": {"content": json.dumps({"events": []})},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 8,
                                  "completion_tokens_details": {"reasoning_tokens": 3}},
                    }
                return {
                    "choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 2},
                }

            with patch.object(layer3_api, "post_json", side_effect=post), \
                    patch.dict("os.environ", {"TEST_KEY": "secret"}), contextlib.redirect_stderr(io.StringIO()):
                counts = self.run_cli("run", "--workdir", work, "--base-url", "https://api.example/v1",
                                      "--api-key-env", "TEST_KEY")
            self.assertEqual(counts, {
                "answered": 1, "blocked": 1, "split_requests": 1, "calls": 3,
                "input_tokens": 210, "output_tokens": 20, "cached_tokens": 20, "reasoning_tokens": 3,
            })
            (response_path,) = list((work / "responses").iterdir())
            stored = json.loads(response_path.read_text(encoding="utf-8"))
            self.assertEqual(stored, {
                "blocked": True,
                "finish_reason": "content_filter",
                "splits": 2,
                "usage": {
                    "input_tokens": 210, "output_tokens": 20, "cached_tokens": 20, "reasoning_tokens": 3, "calls": 3,
                },
            })
            ingest_counts = self.run_cli("ingest", "--cohort", cohort, "--workdir", work,
                                         "--output", root / "layer3.jsonl")
            self.assertEqual(ingest_counts, {
                "blocked": 1, "input_tokens": 210, "output_tokens": 20, "cached_tokens": 20, "reasoning_tokens": 3,
            })
            row = json.loads((root / "layer3.jsonl").read_text())
            self.assertEqual((row["status"], row["error"]), ("blocked", "blocked"))
            self.assertEqual(row["usage"], {
                "input_tokens": 210, "output_tokens": 20, "cached_tokens": 20, "reasoning_tokens": 3,
            })


if __name__ == "__main__":
    unittest.main()

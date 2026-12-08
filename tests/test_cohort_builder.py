import copy
import hashlib
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from astrosoft_dataset.enrichment.cohort_builder import build_cohort, person_id

URL = "https://www.astro.com/astro-databank/Aabel,_Andreas"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _record(url: str = URL, **overrides) -> dict:
    row = {
        "url": url,
        "title": "Aabel, Andreas",
        "name": "Aabel, Andreas",
        "gender": "M",
        "rodden_rating": "AA",
        "wikipedia_url": "https://en.wikipedia.org/wiki/Andreas_Aabel",
        "categories_textual": ["Vocation : Entertainment : Actor/ Actress"],
        "birth": {
            "date": "21 February 1911",
            "time_24h": "03:00",
            "place_text": "Oslo, Norway",
            "lat_token": "59n55",
            "lon_token": "10e45",
            "timezone_text": "MET h1e (is standard time)",
        },
    }
    row.update(overrides)
    return row


def _with_birth(**birth) -> dict:
    row = _record()
    row["birth"] = {**copy.deepcopy(row["birth"]), **birth}
    return row


class CohortBuilderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.input = self.root / "raw.jsonl"
        self.output = self.root / "out" / "cohort.jsonl"
        self.rejected = self.root / "out" / "cohort_rejected.jsonl"

    def run_build(self, rows, **kwargs):
        _write_jsonl(self.input, rows)
        counts = build_cohort(self.input, self.output, self.rejected, **kwargs)
        return counts, _read_jsonl(self.output), _read_jsonl(self.rejected)

    def reason(self, row, **kwargs):
        counts, accepted, rejected = self.run_build([row], **kwargs)
        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)
        return rejected[0]["reject_reason"]

    def test_person_id(self):
        expected = "adb_" + hashlib.sha1(URL.encode("utf-8")).hexdigest()[:12]
        self.assertEqual(person_id(URL), expected)

    def test_accepted_row_matches_contract(self):
        counts, accepted, rejected = self.run_build([_record()])
        self.assertEqual(rejected, [])
        self.assertEqual(
            accepted,
            [
                {
                    "person_id": person_id(URL),
                    "adb_url": URL,
                    "name": "Aabel, Andreas",
                    "gender": "M",
                    "rodden_rating": "AA",
                    "birth": {
                        "local_date": "1911-02-21",
                        "local_time": "03:00",
                        "tz_raw": "MET h1e (is standard time)",
                        "tz_token_family": "h",
                        "utc_offset_seconds": 3600,
                        "utc_iso": "1911-02-21T02:00:00Z",
                        "place_text": "Oslo, Norway",
                        "lat": 59.91667,
                        "lon": 10.75,
                        "qa_flags": [],
                    },
                    "external_ids": {
                        "wikidata_qid": None,
                        "wikipedia_url": "https://en.wikipedia.org/wiki/Andreas_Aabel",
                        "wikipedia_lang": "en",
                    },
                }
            ],
        )
        self.assertAlmostEqual(accepted[0]["birth"]["lat"], 59.91667, places=4)

    def test_name_falls_back_to_title_and_missing_wikipedia(self):
        row = _record(name=None, wikipedia_url="  ")
        _, accepted, _ = self.run_build([row])
        self.assertEqual(accepted[0]["name"], "Aabel, Andreas")
        self.assertEqual(
            accepted[0]["external_ids"],
            {"wikidata_qid": None, "wikipedia_url": None, "wikipedia_lang": None},
        )

    def test_unparseable_wikipedia_url_keeps_url_without_lang(self):
        _, accepted, _ = self.run_build([_record(wikipedia_url="not a url")])
        self.assertEqual(accepted[0]["external_ids"]["wikipedia_url"], "not a url")
        self.assertIsNone(accepted[0]["external_ids"]["wikipedia_lang"])

    def test_reject_reasons(self):
        self.assertEqual(self.reason(_record(rodden_rating="B")), "rating_not_selected")
        self.assertEqual(self.reason(_record(rodden_rating=None)), "rating_not_selected")
        self.assertEqual(self.reason(_record(gender=None)), "non_human")
        self.assertEqual(self.reason(_with_birth(time_24h=None)), "missing_birth_fields")
        self.assertEqual(self.reason(_with_birth(lat_token="  ")), "missing_birth_fields")
        self.assertEqual(self.reason(_record(birth="oops")), "missing_birth_fields")
        self.assertEqual(
            self.reason(_with_birth(timezone_text="garbage")), "unparseable_timezone"
        )
        self.assertEqual(
            self.reason(_with_birth(date="31 Februember 1911")),
            "unparseable_birth_datetime",
        )
        self.assertEqual(
            self.reason(_with_birth(date="1 January 1850")), "birth_year_below_floor"
        )
        self.assertEqual(
            self.reason(_with_birth(lat_token="zzz")), "unparseable_coordinates"
        )

    def test_precedence(self):
        both = _record(rodden_rating="B", gender=None)
        self.assertEqual(self.reason(both), "rating_not_selected")
        row = _with_birth(time_24h=None, timezone_text="garbage")
        row["gender"] = "X"
        self.assertEqual(self.reason(row), "non_human")
        row = _with_birth(timezone_text="garbage", date="1 January 1850", lat_token="zzz")
        self.assertEqual(self.reason(row), "unparseable_timezone")
        row = _with_birth(date="1 January 1850", lat_token="zzz")
        self.assertEqual(self.reason(row), "birth_year_below_floor")

    def test_non_person_titles_and_mundane_category(self):
        for title in (
            "Accident: Titanic",
            "  mundane: Chart",
            "UFO sighting",
            "Sports: Final",
            "Entertainment: Film",
            "Crime: Heist",
            "Conjoined Twins: Chang",
            "Animal: Dog",
        ):
            with self.subTest(title=title):
                self.assertEqual(self.reason(_record(title=title)), "non_human")
        self.assertEqual(
            self.reason(_record(categories_textual=["Mundane\xa0: Disasters\xa0: Accidents"])),
            "non_human",
        )
        astrologer = _record(categories_textual=["Vocation : Writers : Astrology (Mundane books)"])
        _, accepted, rejected = self.run_build([astrologer])
        self.assertEqual((len(accepted), rejected), (1, []))

    def test_data_source_text_in_timezone_is_accepted(self):
        row = _with_birth(
            timezone_text="MET h1e (is standard time) Data source: Birth certificate"
        )
        _, accepted, _ = self.run_build([row])
        self.assertEqual(accepted[0]["birth"]["tz_raw"], "MET h1e (is standard time)")
        self.assertNotIn("Data source", accepted[0]["birth"]["tz_raw"])

    def test_meridian_flag(self):
        near = _with_birth(timezone_text="PMT m10e45 (is standard time)")
        far = _with_birth(timezone_text="PMT m2e2015 (is standard time)")
        near["url"] = URL + "_near"
        near["title"] = "Aabel, Near"
        far["url"] = URL + "_far"
        far["title"] = "Aabel, Far"
        # Paris Mean Time (2.3375 E) for a birth at 2.25 W: close in magnitude, 4.6 degrees apart.
        opposite = _with_birth(timezone_text="LST m2e2015 (is standard time)", lon_token="2w15")
        opposite["url"] = URL + "_opposite"
        opposite["title"] = "Aabel, Opposite"
        counts, accepted, _ = self.run_build([near, far, opposite])
        self.assertEqual(accepted[0]["birth"]["tz_token_family"], "m")
        self.assertEqual(accepted[0]["birth"]["qa_flags"], [])
        self.assertEqual(accepted[1]["birth"]["qa_flags"], ["meridian_differs_from_lon"])
        self.assertEqual(accepted[2]["birth"]["qa_flags"], ["meridian_differs_from_lon"])
        self.assertEqual(counts["meridian_differs_from_lon"], 2)
        self.assertEqual(counts["tz_family_m"], 3)
        self.assertEqual(counts["tz_family_h"], 0)

    def test_min_birth_year_none_and_custom_ratings(self):
        old = _with_birth(date="1 January 1850")
        self.assertEqual(self.reason(old), "birth_year_below_floor")
        _, accepted, rejected = self.run_build([old], min_birth_year=None)
        self.assertEqual((len(accepted), len(rejected)), (1, 0))
        self.assertEqual(accepted[0]["birth"]["local_date"], "1850-01-01")

        rated = _record(rodden_rating="B")
        _, accepted, _ = self.run_build([rated], ratings=["B"])
        self.assertEqual(accepted[0]["rodden_rating"], "B")
        self.assertEqual(self.reason(_record(), ratings=("B",)), "rating_not_selected")

    def test_order_and_counts(self):
        urls = [f"{URL}_{i}" for i in range(5)]
        rows = [
            _record(urls[0], title="Person, Zero"),
            _record(urls[1], title="Person, One", rodden_rating="C"),
            _record(urls[2], title="Person, Two", gender=None),
            _record(urls[3], title="Person, Three", wikipedia_url=None),
            _record(urls[4], title="Person, Four", rodden_rating="C"),
        ]
        counts, accepted, rejected = self.run_build(rows)
        self.assertEqual([r["adb_url"] for r in accepted], [urls[0], urls[3]])
        self.assertEqual([r["adb_url"] for r in rejected], [urls[1], urls[2], urls[4]])
        self.assertEqual(
            rejected[0],
            {
                "person_id": person_id(urls[1]),
                "adb_url": urls[1],
                "name": "Aabel, Andreas",
                "rodden_rating": "C",
                "reject_reason": "rating_not_selected",
            },
        )
        self.assertEqual(counts["total"], 5)
        self.assertEqual(counts["accepted"], 2)
        self.assertEqual(counts["rejected"], 3)
        self.assertEqual(counts["rating_not_selected"], 2)
        self.assertEqual(counts["non_human"], 1)
        self.assertNotIn("unparseable_timezone", counts)
        self.assertEqual(counts["tz_family_h"], 2)
        self.assertEqual(counts["with_wikipedia_url"], 1)

    def test_errors(self):
        _write_jsonl(self.input, [_record(), _record()])
        with self.assertRaisesRegex(ValueError, r"raw\.jsonl:2: duplicate"):
            build_cohort(self.input, self.output, self.rejected)
        _write_jsonl(self.input, [_record(url="  ")])
        with self.assertRaisesRegex(ValueError, r"raw\.jsonl:1: expected a non-empty url"):
            build_cohort(self.input, self.output, self.rejected)
        _write_jsonl(self.input, [_record(categories_textual="Mundane")])
        with self.assertRaisesRegex(ValueError, r"raw\.jsonl:1: expected an array"):
            build_cohort(self.input, self.output, self.rejected)
        _write_jsonl(self.input, [_record(categories_textual=[1])])
        with self.assertRaisesRegex(ValueError, "array of strings"):
            build_cohort(self.input, self.output, self.rejected)
        _write_jsonl(self.input, [_record()])
        with self.assertRaisesRegex(ValueError, "must all differ"):
            build_cohort(self.input, self.output, self.output)
        with self.assertRaisesRegex(ValueError, "must all differ"):
            build_cohort(self.input, self.input, self.rejected)
        self.assertFalse(self.output.exists())

    def test_output_is_readable_by_layer2_cohort_shape(self):
        _, accepted, _ = self.run_build([_record()])
        row = accepted[0]
        self.assertTrue(row["person_id"].startswith("adb_"))
        self.assertEqual(
            date.fromisoformat(row["birth"]["local_date"]), date(1911, 2, 21)
        )
        self.assertEqual(
            row["external_ids"]["wikipedia_url"],
            "https://en.wikipedia.org/wiki/Andreas_Aabel",
        )

    def test_redirect_dedupe_prefers_canonical_url_either_order(self):
        canonical_url = "https://www.astro.com/astro-databank/Duerk,_Alene"
        redirect_url = "https://www.astro.com/astro-databank/Duerk,_Alene_Bertha"
        for first_canonical in (True, False):
            with self.subTest(first_canonical=first_canonical):
                canon = _record(
                    url=canonical_url,
                    title="Duerk, Alene",
                    name="Duerk, Alene",
                    rodden_rating="A",
                    wikipedia_url=None,
                )
                redir = _record(
                    url=redirect_url,
                    title="  Duerk, Alene  ",
                    name="Duerk, Alene",
                    rodden_rating="AA",
                    wikipedia_url="https://en.wikipedia.org/wiki/Alene_Duerk",
                )
                rows = [canon, redir] if first_canonical else [redir, canon]
                counts, accepted, rejected = self.run_build(rows)
                self.assertEqual(len(accepted), 1)
                self.assertEqual(accepted[0]["adb_url"], canonical_url)
                self.assertEqual(
                    accepted[0]["external_ids"],
                    {
                        "wikidata_qid": None,
                        "wikipedia_url": "https://en.wikipedia.org/wiki/Alene_Duerk",
                        "wikipedia_lang": "en",
                    },
                )
                self.assertEqual(
                    rejected,
                    [
                        {
                            "person_id": person_id(redirect_url),
                            "adb_url": redirect_url,
                            "name": "Duerk, Alene",
                            "rodden_rating": "AA",
                            "reject_reason": "duplicate_redirect",
                        }
                    ],
                )
                self.assertEqual(counts["total"], 2)
                self.assertEqual(counts["accepted"], 1)
                self.assertEqual(counts["rejected"], 1)
                self.assertEqual(counts["duplicate_redirect"], 1)
                self.assertEqual(counts["with_wikipedia_url"], 1)

    def test_redirect_dedupe_coalesces_wikipedia_and_handles_percent_encoded_slug(self):
        canonical_url = (
            "https://www.astro.com/astro-databank/Bastide,_Fran%C3%A7ois_R%C3%A9gis"
        )
        ascii_redirect = "https://www.astro.com/astro-databank/Bastide,_Francois_Regis"
        wiki_url = "https://fr.wikipedia.org/wiki/Fran%C3%A7ois-R%C3%A9gis_Bastide"

        redirect_row = _with_birth(
            timezone_text="PMT m2e2015 (is standard time)",
            lon_token="2w15",
        )
        redirect_row.update(
            url=ascii_redirect,
            title="Bastide, François Régis",
            name="Bastide, François Régis",
            wikipedia_url=wiki_url,
        )
        canonical_row = _record(
            url=canonical_url,
            title="Bastide, François Régis",
            name="Bastide, François Régis",
            wikipedia_url=None,
        )

        counts, accepted, rejected = self.run_build([redirect_row, canonical_row])
        self.assertEqual([r["adb_url"] for r in accepted], [canonical_url])
        self.assertEqual(
            accepted[0]["external_ids"],
            {
                "wikidata_qid": None,
                "wikipedia_url": wiki_url,
                "wikipedia_lang": "fr",
            },
        )
        self.assertEqual([r["adb_url"] for r in rejected], [ascii_redirect])
        self.assertEqual(rejected[0]["reject_reason"], "duplicate_redirect")
        # Counts reflect final kept row only (h family, no meridian flag, coalesced wiki).
        self.assertEqual(counts["total"], 2)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(counts["rejected"], 1)
        self.assertEqual(counts["duplicate_redirect"], 1)
        self.assertEqual(counts["with_wikipedia_url"], 1)
        self.assertEqual(counts["tz_family_h"], 1)
        self.assertEqual(counts["tz_family_m"], 0)
        self.assertEqual(counts["meridian_differs_from_lon"], 0)

    def test_redirect_dedupe_tie_breaking_when_no_url_matches_title(self):
        # 1) wikipedia_url beats missing wikipedia_url even when missing has higher rating / earlier order
        no_wiki_aa = _record(
            url="https://www.astro.com/astro-databank/Alias_One",
            title="Person, Alpha",
            rodden_rating="AA",
            wikipedia_url=None,
        )
        with_wiki_a = _record(
            url="https://www.astro.com/astro-databank/Alias_Two",
            title="Person, Alpha",
            rodden_rating="A",
            wikipedia_url="https://en.wikipedia.org/wiki/Alpha",
        )
        counts, accepted, rejected = self.run_build([no_wiki_aa, with_wiki_a])
        self.assertEqual([r["adb_url"] for r in accepted], [with_wiki_a["url"]])
        self.assertEqual(rejected[0]["adb_url"], no_wiki_aa["url"])
        self.assertEqual(counts["duplicate_redirect"], 1)

        # 2) Higher Rodden rating (AA > A > others) when both lack/have wikipedia_url
        rating_b = _record(
            url="https://www.astro.com/astro-databank/Beta_One",
            title="Person, Beta",
            rodden_rating="B",
        )
        rating_a = _record(
            url="https://www.astro.com/astro-databank/Beta_Two",
            title="Person, Beta",
            rodden_rating="A",
        )
        rating_aa = _record(
            url="https://www.astro.com/astro-databank/Beta_Three",
            title="Person, Beta",
            rodden_rating="AA",
        )
        _, accepted, rejected = self.run_build(
            [rating_b, rating_a, rating_aa], ratings=("AA", "A", "B")
        )
        self.assertEqual([r["adb_url"] for r in accepted], [rating_aa["url"]])
        self.assertEqual(
            [r["adb_url"] for r in rejected], [rating_b["url"], rating_a["url"]]
        )

        # 3) Earlier appearance wins when canonical match, wikipedia_url, and rating tie
        first = _record(
            url="https://www.astro.com/astro-databank/Gamma_One",
            title="Person, Gamma",
            rodden_rating="AA",
        )
        second = _record(
            url="https://www.astro.com/astro-databank/Gamma_Two",
            title="Person, Gamma",
            rodden_rating="AA",
        )
        _, accepted, rejected = self.run_build([first, second])
        self.assertEqual([r["adb_url"] for r in accepted], [first["url"]])
        self.assertEqual([r["adb_url"] for r in rejected], [second["url"]])

    def test_redirect_dedupe_ignores_empty_titles_and_prior_rejections(self):
        empty_a = _record(
            url="https://www.astro.com/astro-databank/Empty_A",
            title="   ",
            name="Empty A",
        )
        empty_b = _record(
            url="https://www.astro.com/astro-databank/Empty_B",
            title="",
            name="Empty B",
        )
        rejected_rating = _record(
            url="https://www.astro.com/astro-databank/Duerk,_Alene_Old",
            title="Duerk, Alene",
            rodden_rating="C",
        )
        accepted_canon = _record(
            url="https://www.astro.com/astro-databank/Duerk,_Alene",
            title="Duerk, Alene",
            rodden_rating="AA",
        )
        counts, accepted, rejected = self.run_build(
            [empty_a, empty_b, rejected_rating, accepted_canon]
        )
        self.assertEqual(
            [r["adb_url"] for r in accepted],
            [empty_a["url"], empty_b["url"], accepted_canon["url"]],
        )
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["reject_reason"], "rating_not_selected")
        self.assertNotIn("duplicate_redirect", counts)


if __name__ == "__main__":
    unittest.main()

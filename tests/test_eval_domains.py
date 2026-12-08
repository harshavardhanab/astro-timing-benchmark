import unittest

from astrosoft_dataset.enrichment.schema import BHAVA_TAGS, EVENT_TYPES
from astrosoft_dataset.eval import domains


class DomainsTest(unittest.TestCase):
    def test_all_types_mapped(self):
        types = [t for t in EVENT_TYPES if t != "unmapped"]
        self.assertEqual(len(types), 33)
        self.assertEqual(set(types), set(domains.EVENT_TYPE_TO_DOMAIN))
        self.assertEqual(set(types), set(domains.EVENT_TYPE_TO_VARGA))
        self.assertEqual(len(domains.DOMAINS), 7)
        for t in types:
            self.assertIn(domains.domain_of(t), domains.DOMAINS)
            self.assertRegex(domains.target_varga(t), r"^D\d+$")

    def test_every_domain_used_and_configured(self):
        used = set(domains.EVENT_TYPE_TO_DOMAIN.values())
        self.assertEqual(used, set(domains.DOMAINS))
        for d in domains.DOMAINS:
            self.assertEqual(domains.DOMAIN_BHAVAS[d][0], domains.DOMAIN_PRIMARY_BHAVA[d])
            self.assertTrue(domains.DOMAIN_KARAKAS[d])

    def test_task_b_types_valid(self):
        self.assertEqual(len(domains.TASK_B_TARGET_TYPES), 13)
        for t in domains.TASK_B_TARGET_TYPES:
            self.assertIn(t, EVENT_TYPES)
            self.assertNotEqual(t, "unmapped")

    def test_varga_routing(self):
        self.assertEqual(domains.target_varga("child_birth"), "D7")
        self.assertEqual(domains.target_varga("marriage"), "D9")
        self.assertEqual(domains.target_varga("career_milestone"), "D10")
        self.assertEqual(domains.target_varga("education_milestone"), "D24")
        self.assertEqual(domains.target_varga("death_self"), "D30")
        self.assertEqual(domains.target_varga("financial_gain"), "D2")

    def test_target_bhavas(self):
        self.assertEqual(domains.target_bhavas("marriage"), tuple(BHAVA_TAGS["marriage"]))
        self.assertEqual(domains.target_bhavas("marriage")[0], 7)

    def test_unknown_raises_value_error(self):
        for fn in (domains.domain_of, domains.target_bhavas, domains.target_varga):
            with self.assertRaises(ValueError):
                fn("unmapped")
            with self.assertRaises(ValueError):
                fn("nonsense")


if __name__ == "__main__":
    unittest.main()

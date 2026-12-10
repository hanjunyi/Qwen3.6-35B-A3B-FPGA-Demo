# Created by hanjunyi
"""Host contracts for wave 20: per-layer pool plan, uniform default unchanged."""
import json
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.expert_policy import ExpertPolicy
from runtime.expert_cache import ExpertCache


class Wave20Tests(unittest.TestCase):
    def test_uniform_policy_is_unchanged(self):
        p = ExpertPolicy(24, 'decay_lfu', 16)
        self.assertEqual(p.slots, 24)
        self.assertEqual(p.slots_by_layer, [24] * 40)
        self.assertEqual([len(x['tags']) for x in p.layers], [24] * 40)
        plan = p.begin(3, [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertLess(max(plan.slots.values()), 24)
        p.commit(plan)

    def test_pool_policy_addresses_are_disjoint(self):
        plan = [60, 112] + [86] * 38
        p = ExpertPolicy(plan, 'decay_lfu', 16)
        self.assertEqual(p.slots_by_layer, plan)
        self.assertEqual([len(x['tags']) for x in p.layers], plan)
        self.assertEqual(p.slots, max(plan))
        # Cache address mapping uses cumulative prefixes; verify no overlap.
        cache = object.__new__(ExpertCache)
        cache.base = 0
        cache.stride = 4096
        cache.staging = 40 * 86 * 4096
        cache.staging_slot = p.slots
        cache.cumulative = []
        total = 0
        for count in plan:
            cache.cumulative.append(total)
            total += count
        used = set()
        for layer, count in enumerate(plan):
            for slot in range(count):
                address = cache.address(layer, slot)
                self.assertNotIn(address, used)
                used.add(address)
        self.assertEqual(len(used), total)
        self.assertEqual(total, 3440)

    def test_cli_and_plan_schema(self):
        cli = (ROOT / 'tools/generate.py').read_text()
        self.assertIn("'--expert-cache-pool',default=None", cli)
        self.assertIn("plan.get('schema')!='q36-expert-pool-v1'", cli)
        self.assertIn("'expert_cache_pool':args.expert_cache_pool", cli)
        plan = json.loads((ROOT / 'evidence/expert_pool_plan_v1.json').read_text())
        self.assertEqual(plan['schema'], 'q36-expert-pool-v1')
        self.assertEqual(len(plan['slots']), 40)
        self.assertEqual(sum(plan['slots']), 40 * plan['budget_slots_per_layer'])
        self.assertFalse(plan['production_promoted'])

    def test_new_files_attribution(self):
        for name in ('tools/build_expert_pool_plan.py', 'tools/compare_cache_policy.py',
                     'tools/compare_expert_pool.py'):
            self.assertIn('Created by hanjunyi', (ROOT / name).read_text()[:160], name)


if __name__ == '__main__':
    unittest.main()

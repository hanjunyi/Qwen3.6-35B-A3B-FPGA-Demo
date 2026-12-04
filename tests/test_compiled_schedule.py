# Created by hanjunyi
"""Check local backend header contract; no callback schedule remains."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


class BackendHeaderTests(unittest.TestCase):
    def test_local_headers(self):
        manifest=json.loads((ROOT/'generated/model_manifest.json').read_text())
        self.assertEqual(manifest['pipeline'],'adr graph -> transform.infer_type -> backend.build -> get_source')
        for graph in manifest['subgraphs']:
            data=(ROOT/'generated'/graph['header']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),graph['sha256'])
            self.assertIn(b'CSB_Write(',data);self.assertIn(b'load_params(',data)
            self.assertNotIn(b'q36_schedule',data)

    def test_gdn_outputs_not_aliased(self):
        manifest=json.loads((ROOT/'generated/model_manifest.json').read_text())
        graph=next(g for g in manifest['subgraphs'] if g['name']=='qwen36_gdn_projection')
        ranges=[(o['address'],o['address']+o['bytes_per_port']) for o in graph['outputs']]
        for i,(a,b) in enumerate(ranges):
            for c,d in ranges[i+1:]:self.assertTrue(b<=c or d<=a)

if __name__=='__main__':unittest.main()

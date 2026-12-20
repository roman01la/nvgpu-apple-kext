"""Host-only boundary and randomized binary-layout tests. Run from compute/."""
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rt_bvh as bvh


class LayoutTests(unittest.TestCase):
    def test_gpu_layout(self):
        for n in range(1, 1729):
            layout = bvh.gpu_blas_layout(n)
            level = n
            nodes = depth = 0
            while True:
                level = (level + 11) // 12
                nodes += level
                depth += 1
                if level == 1:
                    break
            self.assertEqual(layout["depth"], depth)
            self.assertEqual(layout["leaf_base"], 0x380 + nodes * 128)
            self.assertEqual(layout["tot_size"], 0x380 + (nodes + n) * 128)
        for n in (-1, 0, 1729, 4097):
            with self.assertRaises(ValueError):
                bvh.gpu_blas_layout(n)

    def test_no_alias(self):
        for bits in (12, 16, 20, 24, 28):
            p, g = 1 << bits, 1 << (28 - bits)
            self.assertEqual(bvh.choose_prim_bits(p, g - 1), bits)
            self.assertEqual(bvh.decode_tri_ref(bvh.encode_tri_ref(p-1, g-1, bits)),
                             (p-1, g-1))
            for i, j in ((p, 0), (0, g), (-1, 0), (0, -1)):
                with self.assertRaises(ValueError):
                    bvh.encode_tri_ref(i, j, bits)
            with self.assertRaises(ValueError):
                bvh.choose_prim_bits(p, g)
        for gid in (1 << 32, -1, 1.25):
            with self.assertRaises(ValueError):
                bvh.build_blackwell_blas(np.zeros((1, 3, 3)), [gid])

    def test_cpu_random_scenes(self):
        rng = np.random.default_rng(5070)
        for n in (1, 11, 12, 13, 143, 144, 145, 1727, 1728, 1729, 4096, 4097, 20737):
            tris = rng.standard_normal((n, 3, 3)).astype(np.float32)
            geom = rng.integers(0, 128, size=n, dtype=np.uint32)
            blas = bvh.build_blackwell_blas(tris, geom)
            data = blas.relocate(0x123400000)
            self.assertEqual(struct.unpack_from("<Q", data, 0xd0)[0], 0x123400000)
            start, = struct.unpack_from("<I", data, 0x10)
            self.assertEqual(start + 128*n, len(data))
            ids = set()
            for offset in range(start, len(data), 128):
                word, tag = struct.unpack_from("<II", data, offset+120)
                self.assertEqual(tag, 0x20007fff)
                p, g = bvh.decode_tri_ref(word)
                self.assertLess(p, n)
                self.assertEqual(g, int(geom[p]))
                self.assertEqual(data[offset:offset+36], tris[p].tobytes())
                ids.add(p)
            self.assertEqual(len(ids), n)


if __name__ == "__main__":
    unittest.main()

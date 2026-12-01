"""Verify 2cm pothole & two-wheel trench world and closed watertight mesh."""
from collections import Counter
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
DESCRIPTION = ROOT / 'src/nino_description'


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def canonical(element):
    return (element.tag, sorted(element.attrib.items()), (element.text or '').strip(),
            tuple(canonical(child) for child in element))


class PotholeWorldTests(unittest.TestCase):
    def setUp(self):
        self.world = ET.parse(DESCRIPTION / 'worlds/long_hall_pothole_2cm.sdf').find('world')
        self.original = ET.parse(DESCRIPTION / 'worlds/long_hall.sdf').find('world')
        self.track = self.world.find("model[@name='pothole_track_2cm']")
        self.vertices, self.normals, self.faces = [], [], []
        for line in (DESCRIPTION / 'meshes/pothole_track_2cm.obj').read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'v':
                self.vertices.append(tuple(map(float, fields[1:])))
            elif fields[0] == 'vn':
                self.normals.append(tuple(map(float, fields[1:])))
            elif fields[0] == 'f':
                self.faces.append([tuple(int(i)-1 for i in token.split('//')) for token in fields[1:]])

    def test_original_hall_walls_lighting_and_physics_preserved(self):
        for path in ('physics', 'scene', 'gravity', "model[@name='enclosed_hall']"):
            self.assertEqual(canonical(self.original.find(path)), canonical(self.world.find(path)))
        self.assertEqual([canonical(e) for e in self.original.findall('light')],
                         [canonical(e) for e in self.world.findall('light')])
        self.assertEqual(self.world.get('name'), self.original.get('name'))

    def test_track_model_mesh_and_no_cables(self):
        self.assertEqual({e.get('name') for e in self.world.findall('model')},
                         {'enclosed_hall', 'pothole_track_2cm'})
        self.assertFalse(self.world.findall('.//cylinder'))
        self.assertEqual(self.track.findtext('static'), 'true')
        meshes = self.track.findall('link/*/geometry/mesh')
        self.assertEqual(len(meshes), 2)
        self.assertEqual(canonical(meshes[0]), canonical(meshes[1]))
        for mesh in meshes:
            self.assertEqual(mesh.findtext('scale'), '1 1 1')
            self.assertTrue((DESCRIPTION / 'worlds' / mesh.findtext('uri')).resolve().is_file())

    def test_watertight_outward_mesh_and_gentle_driving_slopes(self):
        edges = Counter()
        volume = 0.0
        for face in self.faces:
            self.assertEqual(len(face), 3)
            idx = [p[0] for p in face]
            a, b, c = [self.vertices[i] for i in idx]
            normal = cross(tuple(y-x for x, y in zip(a, b)), tuple(y-x for x, y in zip(a, c)))
            mag = math.sqrt(dot(normal, normal))
            self.assertGreater(mag, 1e-12)
            volume += dot(a, cross(b, c)) / 6.0
            for i, j in zip(idx, idx[1:] + idx[:1]):
                edges[(i, j)] += 1
            for _, n_idx in face:
                declared = self.normals[n_idx]
                self.assertAlmostEqual(dot(normal, declared) / mag, 1.0, places=6)
            # Every upward-facing driving surface must have a gentle slope <= 25 degrees
            # (gentle ~12.5 deg rim + realistic +/-3 mm bumpy floor inside cavities).
            if normal[2] > 0:
                slope_deg = math.degrees(math.acos(min(1.0, normal[2] / mag)))
                self.assertLessEqual(slope_deg, 25.0)
            else:
                # Only bottom (z=0) or outer y=+/-1 side walls may be non-upward.
                self.assertTrue(
                    all(abs(v[2]) < 1e-9 for v in (a, b, c))
                    or all(abs(abs(v[1]) - 1.0) < 1e-9 for v in (a, b, c))
                )
        for (i, j), count in edges.items():
            self.assertEqual(count, 1)
            self.assertEqual(edges[(j, i)], 1)
        self.assertGreater(volume, 0.0)

    def test_exact_2cm_depth_circular_potholes_and_bumpy_interior(self):
        xs = [v[0] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        self.assertAlmostEqual(min(xs), 0.80)
        self.assertAlmostEqual(max(xs), 10.20)
        self.assertAlmostEqual(min(zs), 0.0)
        self.assertAlmostEqual(max(zs), 0.024)
        # Circular pothole core around (2.0, +0.20) must have ~2 cm nominal depth and non-flat bumpy floor.
        core_zs = [v[2] for v in self.vertices if v[2] > 1e-6 and math.hypot(v[0]-2.0, v[1]-0.20) <= 0.11]
        self.assertGreater(len(core_zs), 5)
        self.assertGreater(max(core_zs) - min(core_zs), 0.002)  # Bumpy interior floor
        mean_depth = 0.024 - sum(core_zs) / len(core_zs)
        self.assertTrue(0.017 <= mean_depth <= 0.023)
        # Corner of enclosing square (r = 0.18*sqrt(2) > 0.20) must remain at deck height (circular, not square).
        corner_zs = [v[2] for v in self.vertices if abs(v[0]-2.18) <= 0.025 and abs(v[1]-0.38) <= 0.025 and v[2] > 1e-6]
        self.assertTrue(corner_zs and all(abs(z - 0.024) < 1e-6 for z in corner_zs))

    def test_2d_map_matches_hall_01(self):
        self.assertEqual((ROOT / 'maps/hall_pothole_2cm.pgm').read_bytes(),
                         (ROOT / 'maps/hall_01.pgm').read_bytes())
        def fields(path):
            return dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
        orig = fields(ROOT / 'maps/hall_01.yaml')
        new = fields(ROOT / 'maps/hall_pothole_2cm.yaml')
        image = new.pop('image').strip()
        orig.pop('image')
        self.assertEqual(new, orig)
        self.assertEqual(image, 'hall_pothole_2cm.pgm')


if __name__ == '__main__':
    unittest.main()

"""Check two uphill/flat/downhill platforms and unchanged Hall_01 base."""
from collections import Counter
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[3]
DESCRIPTION=ROOT/'src/nino_description'


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def dot(a,b):return sum(x*y for x,y in zip(a,b))


def canonical(element):
    return (element.tag,sorted(element.attrib.items()),(element.text or '').strip(),
            tuple(canonical(child) for child in element))


class RampWorldTests(unittest.TestCase):
    def setUp(self):
        self.world=ET.parse(DESCRIPTION/'worlds/long_hall_ramp_7cm.sdf').find('world')
        self.original=ET.parse(DESCRIPTION/'worlds/long_hall.sdf').find('world')
        self.ramps=[self.world.find("model[@name='ramp_7cm_01']"),self.world.find("model[@name='ramp_7cm_02']")]
        self.vertices=[];self.normals=[];self.faces=[]
        for line in (DESCRIPTION/'meshes/ramp_7cm.obj').read_text().splitlines():
            fields=line.split()
            if not fields:continue
            if fields[0]=='v':self.vertices.append(tuple(map(float,fields[1:])))
            if fields[0]=='vn':self.normals.append(tuple(map(float,fields[1:])))
            if fields[0]=='f':self.faces.append([tuple(int(i)-1 for i in token.split('//')) for token in fields[1:]])

    def test_original_floor_walls_lighting_and_physics_are_preserved(self):
        for path in ('physics','scene','gravity',"model[@name='enclosed_hall']"):
            self.assertEqual(canonical(self.original.find(path)),canonical(self.world.find(path)))
        self.assertEqual([canonical(e) for e in self.original.findall('light')],
                         [canonical(e) for e in self.world.findall('light')])
        self.assertEqual(self.world.get('name'),self.original.get('name'))

    def test_no_cables_and_two_static_platforms_with_four_metre_clear_gap(self):
        self.assertEqual({e.get('name') for e in self.world.findall('model')},
                         {'enclosed_hall', 'ramp_7cm_01', 'ramp_7cm_02', 'arch_ramp_7cm_01'})
        self.assertFalse(self.world.findall('.//cylinder'))
        poses=[]
        for ramp in self.ramps:
            self.assertEqual(ramp.findtext('static'),'true')
            meshes=ramp.findall('link/*/geometry/mesh')
            self.assertEqual(len(meshes),2)
            self.assertEqual(canonical(meshes[0]),canonical(meshes[1]))
            for mesh in meshes:
                self.assertEqual(mesh.findtext('scale'),'1 1 1')
                self.assertTrue((DESCRIPTION/'worlds'/mesh.findtext('uri')).resolve().is_file())
            pose=list(map(float,ramp.findtext('pose').split()))
            self.assertEqual(pose[1:],[0.,0.,0.,0.,0.]);poses.append(pose)
            self.assertTrue(-2<pose[0]-.52 and pose[0]+.52<12)
        self.assertAlmostEqual((poses[1][0]-.52)-(poses[0][0]+.52),4.)
        arch = self.world.find("model[@name='arch_ramp_7cm_01']")
        self.assertEqual(arch.findtext('static'), 'true')
        arch_pose = list(map(float, arch.findtext('pose').split()))
        self.assertEqual(arch_pose, [5.52, 0., 0., 0., 0., 0.])
        arch_verts, arch_faces = [], []
        for line in (DESCRIPTION / 'meshes/arch_ramp_7cm.obj').read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'v':
                arch_verts.append(tuple(map(float, fields[1:])))
            elif fields[0] == 'f':
                arch_faces.append([int(tok.split('//')[0]) - 1 for tok in fields[1:]])
        sizes = [max(v[k] for v in arch_verts) - min(v[k] for v in arch_verts) for k in range(3)]
        for actual, expected in zip(sizes, (0.55, 2.0, 0.07)):
            self.assertAlmostEqual(actual, expected, places=5)
        arch_edges = Counter()
        for f in arch_faces:
            for i, j in zip(f, f[1:] + f[:1]):
                arch_edges[(i, j)] += 1
        for (i, j), cnt in arch_edges.items():
            self.assertEqual(cnt, 1)
            self.assertEqual(arch_edges[(j, i)], 1)

    def test_exact_dimensions_and_closed_outward_mesh_volume(self):
        self.assertEqual(len(self.vertices),8)
        sizes=[max(v[k] for v in self.vertices)-min(v[k] for v in self.vertices) for k in range(3)]
        for actual,expected in zip(sizes,(1.04,2.,.07)):self.assertAlmostEqual(actual,expected)
        edges=Counter();volume=0.
        centre=tuple(sum(v[k] for v in self.vertices)/len(self.vertices) for k in range(3))
        for face in self.faces:
            self.assertEqual(len(face),3)
            indices=[p[0] for p in face]
            a,b,c=[self.vertices[i] for i in indices]
            normal=cross(tuple(y-x for x,y in zip(a,b)),tuple(y-x for x,y in zip(a,c)))
            self.assertGreater(dot(normal,tuple(a[k]-centre[k] for k in range(3))),0)
            volume+=dot(a,cross(b,c))/6
            for i,j in zip(indices,indices[1:]+indices[:1]):edges[(i,j)]+=1
            for _,n in face:
                declared=self.normals[n]
                self.assertAlmostEqual(dot(declared,declared),1,places=9)
                self.assertAlmostEqual(dot(normal,declared)/math.sqrt(dot(normal,normal)),1,places=9)
        for (i,j),count in edges.items():
            self.assertEqual(count,1);self.assertEqual(edges[(j,i)],1)
        self.assertAlmostEqual(volume,2*.07*(.50+.27))

    def test_planar_uphill_flat_half_metre_then_downhill_with_no_vertical_drop(self):
        tops=[];kinds=Counter()
        for face in self.faces:
            points=[self.vertices[i] for i,_ in face]
            a,b,c=points
            normal=cross(tuple(y-x for x,y in zip(a,b)),tuple(y-x for x,y in zip(a,c)))
            if normal[2]>0:
                tops.append(face)
                if normal[0]<-1e-12:
                    kinds['up']+=1
                    for x,y,z in points:self.assertAlmostEqual(z,(x+.52)*.07/.27)
                elif normal[0]>1e-12:
                    kinds['down']+=1
                    for x,y,z in points:self.assertAlmostEqual(z,(.52-x)*.07/.27)
                else:
                    kinds['flat']+=1
                    for x,y,z in points:
                        self.assertAlmostEqual(z,.07);self.assertLessEqual(abs(x),.25)
            # No vertical face perpendicular to travel, at either end.
            self.assertFalse(abs(normal[0])>1e-12 and abs(normal[1])<1e-12 and abs(normal[2])<1e-12)
        self.assertEqual(len(tops),6)
        self.assertEqual(kinds,dict(up=2,flat=2,down=2))

    def test_2d_map_pixels_origin_and_resolution_match_hall_01(self):
        self.assertEqual((ROOT/'maps/hall_ramp_7cm.pgm').read_bytes(),(ROOT/'maps/hall_01.pgm').read_bytes())
        def fields(path):return dict(line.split(':',1) for line in path.read_text().splitlines() if ':' in line)
        original=fields(ROOT/'maps/hall_01.yaml');new=fields(ROOT/'maps/hall_ramp_7cm.yaml')
        image=new.pop('image').strip();original.pop('image')
        self.assertEqual(new,original)
        self.assertEqual(image,'hall_ramp_7cm.pgm')

    def test_floor_visual_collision_and_platform_bases_share_zero_height(self):
        hall=self.world.find("model[@name='enclosed_hall']/link")
        for name in ('collision','visual'):
            floor=hall.find(f"{name}[@name='floor_{name}']")
            z=float(floor.findtext('pose').split()[2])
            thickness=float(floor.findtext('geometry/box/size').split()[2])
            self.assertAlmostEqual(z+thickness/2,0.)
        for ramp in self.ramps:
            self.assertAlmostEqual(float(ramp.findtext('pose').split()[2])+min(v[2] for v in self.vertices),0.)

    def test_hall_camera_starts_inside_room_and_above_platforms(self):
        config=(DESCRIPTION/'config/hall_ramp.gui.config').read_text()
        xml=ET.fromstring('<root>'+config[config.index('<!-- Quick start'): ]+'</root>')
        pose=list(map(float,xml.find("plugin[@filename='MinimalScene']/camera_pose").text.split()))
        self.assertTrue(-2<pose[0]<12 and -2<pose[1]<2)
        self.assertTrue(.5<pose[2]<3)


if __name__=='__main__':unittest.main()

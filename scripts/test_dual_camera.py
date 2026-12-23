"""Offline perception, planning, two-camera inventory and web isolation tests."""
from pathlib import Path
import unittest

from run_pick_place import use_project_environment
if __name__=='__main__':
    use_project_environment()
import numpy as np
import dual_mission
from dual_vision import plane_and_support, plan_grasp
from dual_web import metadata
import ward_console


class DualTests(unittest.TestCase):
    def test_inventory(self):
        m=dual_mission.build(101,2)
        self.assertEqual(m.ncam,2)
        self.assertEqual({m.camera(i).name for i in range(m.ncam)}, {'basket_camera','wrist_camera'})

    def test_measured_plane_moves(self):
        yy,xx=np.mgrid[0:400,0:600]
        for h,u in ((.24,0),(.382,.55)):
            x=xx*.001+u
            y=yy*.001-.08
            world=np.stack([x,y,h+.013*x-.008*y],axis=2)
            world[172:224,202:237,2]+=.075
            valid=np.ones(xx.shape,bool)
            valid[:,:40]=False
            dz,inside,fit=plane_and_support(world,valid)
            np.testing.assert_allclose(fit['abc'],[.013,-.008,h],atol=1.e-5)
            self.assertTrue(inside[186,220])
            self.assertFalse(inside[190,30])
            self.assertAlmostEqual(dz[186,220],.075)

    def test_missing_depth(self):
        with self.assertRaisesRegex(ValueError,'TABLE_DEPTH_MISSING'):
            plane_and_support(np.zeros((120,160,3)),np.zeros((120,160),bool))

    def test_geometry_only(self):
        for sign,height,z in ((-1,.09,.25),(1,.08,.42)):
            obj=dict(slot=1,center_xy_m=[.13*sign,.46],height_m=height,radius_m=.021,table_z_m=z)
            grip=plan_grasp(obj,[obj])
            self.assertAlmostEqual(grip['grasp_world_m'][2],z+.42*height)
            self.assertLess(grip['close_yaw_world_rad']*sign,0)

    def test_blocked_fingers(self):
        obj=dict(slot=1,center_xy_m=[0,.47],height_m=.084,radius_m=.021,table_z_m=.32)
        with self.assertRaisesRegex(ValueError,'FINGER_CORRIDOR_BLOCKED'):
            plan_grasp(obj,[obj,dict(obj,slot=2,center_xy_m=[.045,.47])])

    def test_console_has_only_approved_images(self):
        for path in ['../logs','result.json','../../anything.jpg','depth.npy','api-key','/frames/0000b.jpg']:
            self.assertFalse(ward_console.PICTURE.fullmatch(path))
        self.assertTrue(ward_console.PICTURE.fullmatch('frames/0000t.jpg'))
        data=metadata(Path('.'),dict(qwen=dict(model='example',secret='private'),checks=[],token='private'))
        self.assertNotIn('private',repr(data))


if __name__=='__main__':
    unittest.main()

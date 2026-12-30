"""Offline recording checks using synthetic camera and map images."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run_pick_place import ROOT, use_project_environment

if __name__ == '__main__':
    use_project_environment()

import cv2
import numpy as np
import dual_web


class DualVideoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=ROOT / '.tmp')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, shape, color in [('w.jpg', (480,640), (245,20,20)),
                                   ('b.jpg', (300,400), (20,245,20)),
                                   ('t.jpg', (480,640), (20,20,245)),
                                   ('grid.png', (280,400), (30,30,30))]:
            self.assertTrue(cv2.imwrite(str(self.root/name), np.full((*shape,3),color,np.uint8)))
        self.run = dict(frames=[dict(t=.8, phase='qwen', w='w.jpg', top='t.jpg', b='b.jpg')],
                        checks=[], qwen={}, navigation=[], sim_s=.8,
                        passed=False, failure='QWEN_UNCERTAIN')

    def export(self):
        (self.root/'result.json').write_text(json.dumps(self.run), encoding='utf8')
        dual_web.export(self.root, web=True, mp4=True)

    def test_stopped_during_selection(self):
        self.export()
        self.assertIn('data:image/jpeg;base64,', (self.root/'demo.html').read_text(encoding='utf8'))
        clip = cv2.VideoCapture(str(self.root/'dual.mp4'))
        self.addCleanup(clip.release)
        self.assertEqual(clip.get(cv2.CAP_PROP_FPS),10)
        ok, frame = clip.read()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (720,1280,3))
        for y,x,channel in [(400,400,0), (500,1050,1), (200,1050,2)]:
            self.assertGreater(frame[y,x,channel], 200)
        self.assertTrue(all(clip.grab() for _ in range(9)))
        self.assertFalse(clip.grab())

    def test_latest_pose_between_map_updates(self):
        self.run.update(cell_m=1, grid_origin=[0,0], sim_s=1.2, passed=True, failure=None,
                        navigation=[dict(t=1., map='grid.png', x=20, y=139, path=[[20,139],[100,139]]),
                                    dict(t=1.2,x=60,y=139)])
        self.run['frames'].extend(dict(t=t, phase='navigate', b='b.jpg', top='t.jpg') for t in (1.,1.2))
        frames = list(dual_web._panels(self.root,self.run,10))
        self.assertEqual(len(frames),14)
        self.assertGreater(frames[2][392,64,2],240)
        self.assertLess(frames[2][392,144,2],240)
        self.assertGreater(frames[-1][392,144,2],240)

    def test_encoder_failure_keeps_html(self):
        with patch('imageio_ffmpeg.get_ffmpeg_exe',side_effect=OSError('encoder missing')):
            with self.assertRaisesRegex(OSError, 'encoder missing'):
                self.export()
        self.assertTrue((self.root/'demo.html').is_file())
        self.assertFalse((self.root/'dual.mp4').exists())


if __name__ == '__main__':
    unittest.main()

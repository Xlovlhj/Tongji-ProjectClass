"""Pacing tests. No real sleeps, network or simulator needed."""
import os
import unittest
from mission_clock import MissionClock, RateInput, checked_rate


class SimTime:
    def __init__(self):
        self.value=10.

    def now(self):
        return self.value

    def sleep(self,duration):
        self.value+=duration


class TestClock(unittest.TestCase):
    def setUp(self):
        self.real=SimTime()

    def clock(self,rate,read=None):
        return MissionClock(.4,rate,read,self.real.now,self.real.sleep)

    def test_speed_boundaries(self):
        for v in [0,True,None,'NaN','Infinity',4.001,0.099,-1,{}]:
            with self.assertRaises(ValueError):
                checked_rate(v)
        for v in [0.1,1,1.37,4]:
            self.assertEqual(checked_rate(str(v)),v)

    def test_wall_seconds(self):
        for rate in (.1,.25,1,1.37,2.5,4.):
            clock=self.clock(rate)
            for tick in range(1,2001):
                self.real.sleep(.0002)  # simulated computation
                clock.sync(.4+.002*tick,force=tick==2000)
            self.assertAlmostEqual(self.real.now()-clock.start,4/rate,places=6)

    def test_explicit_suspension(self):
        c=self.clock(1.)
        c.sync(1.4)
        with c.hold('inference'):
            self.real.sleep(3)
        c.sync(2.4)
        self.assertAlmostEqual(c.stats(2.4)['elapsed_wall_s'],5.)
        self.assertEqual(c.stats(2.4)['effective_rate'],1.)

    def test_large_stall_never_triggers_burst(self):
        c=self.clock(1.)
        c.sync(1.4)
        self.real.sleep(4.)
        c.sync(1.5)
        before=self.real.now()
        c.sync(1.6)
        self.assertAlmostEqual(self.real.now()-before,.1)
        self.assertAlmostEqual(c.excess,3.9)

    def test_live_pipe_retimes_subsequent_intervals(self):
        rd,wr=os.pipe()
        self.addCleanup(os.close,rd)
        self.addCleanup(os.close,wr)
        c=self.clock(1.,RateInput(rd))
        c.sync(1.4)
        os.write(wr,b'4\n2\n')
        c.sync(2.4)
        os.write(wr,b'.5\n')
        c.sync(3.4)
        self.assertAlmostEqual(self.real.now()-c.start,3.5)
        self.assertEqual([v['rate'] for v in c.changes],[1.,2.,.5])

    def test_unpaced(self):
        c=self.clock(None)
        c.sync(14.)
        self.assertEqual(self.real.now(),c.start)


if __name__=='__main__':
    unittest.main()

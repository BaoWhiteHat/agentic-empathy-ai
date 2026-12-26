import asyncio
import itertools
import unittest
from unittest.mock import AsyncMock, patch
import orchestrator as o

class PlannerTests(unittest.TestCase):
    def test_every_subset(self):
        for n in range(4):
            for subset in itertools.combinations(o.SOURCES,n):
                with patch.object(o,"metadata",return_value={s:True for s in o.SOURCES}), \
                     patch.object(o,"ask",new=AsyncMock(return_value={"sources":list(subset),"reason":"test"})):
                    result=asyncio.run(o.plan(None,{"message":"request"}))
                    self.assertEqual({s for s in o.SOURCES if result["source_plan"][s]},set(subset))
    def test_unavailable_never_granted(self):
        with patch.object(o,"metadata",return_value={"knowledge":True,"memory":False,"profile":False}), \
             patch.object(o,"ask",new=AsyncMock(return_value={"sources":list(o.SOURCES),"reason":"test"})):
            p=asyncio.run(o.plan(None,{"message":"request"}))["source_plan"]
            self.assertTrue(p["knowledge"]);self.assertFalse(p["memory"]);self.assertFalse(p["profile"])
    def test_one_supplement(self):
        state={"message":"request","source_plan":{"knowledge":False,"memory":False,"profile":False,
            "available":{"knowledge":True,"memory":True,"profile":False}}}
        with patch.object(o,"ask",new=AsyncMock(return_value={"source":"memory","reason":"needed"})):
            p=asyncio.run(o.supplement(None,state))["source_plan"]
            self.assertTrue(p["memory"]);self.assertEqual(p["supplement_steps"],1)
        with patch.object(o,"ask",new=AsyncMock(return_value={"source":"profile","reason":"unavailable"})):
            p=asyncio.run(o.supplement(None,state))["source_plan"]
            self.assertFalse(p["profile"]);self.assertEqual(p["supplement_steps"],0)
    def test_planner_failure_conservative(self):
        with patch.object(o,"metadata",return_value={"knowledge":True,"memory":False,"profile":True}), \
             patch.object(o,"ask",new=AsyncMock(side_effect=ValueError())):
            p=asyncio.run(o.plan(None,{"message":"request"}))["source_plan"]
            self.assertTrue(p["knowledge"]);self.assertTrue(p["profile"]);self.assertFalse(p["memory"])
if __name__=="__main__":unittest.main()

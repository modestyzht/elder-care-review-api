"""Offline guardrail checks. Run with the review API environment, no model required."""
import asyncio
import itertools
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from typing import get_args

import cv2
import httpx
import numpy as np

import fence_regions as fr


def clip_frame(centers):
    frame = np.zeros((270, 480, 3), dtype=np.uint8)
    for point in centers:
        x, y = point if isinstance(point, tuple) else (point, 65)
        cv2.circle(frame, (x, y), 14, (0, 255, 255), 3)
        cv2.line(frame, (x, y+15), (x, y+90), (0, 255, 0), 3)
    return frame


def mock_payload(axis="seat_check"):
    return {"response_format":{"json_schema":{"name":axis}}}


def answer(left="扶栏或探头", right="坐在凳椅上", finish="stop", vertical=False):
    content = json.dumps(dict(upper=left,lower=right) if vertical else dict(left=left, right=right))
    return httpx.Response(200, request=httpx.Request("POST","http://test/"),
                          json={"choices":[{"finish_reason":finish, "message":{"content":content}}]})


class RegionChecks(unittest.TestCase):
    def test_false_detections(self):
        for xs in ([], [20], [100,142]):
            self.assertIsNone(fr.choose_regions([clip_frame(xs)]*5))
        frame=clip_frame([100,380])
        frame[:,:,1]=frame[:,:,2]  # remove the green skeleton
        self.assertIsNone(fr.choose_regions([frame]*5))
        self.assertIsNone(fr.locate_regions(b"invalid mp4"))

    def test_temporal_agreement(self):
        frame=clip_frame([110,350])
        gap=fr.marker_gap(fr.head_marks(frame),frame.shape[1],0)
        self.assertIsNotNone(gap)
        hits=[(gap,frame)]*4
        self.assertIsNone(fr.consensus(hits[:2]+[(None,None)]*10))
        self.assertIsNone(fr.consensus(hits[:2]+[((5,45),frame)]*2+[(None,None)]*8))
        r=fr.consensus(hits+[(None,None)]*8)
        self.assertEqual((r.hits, r.frames),(4,12))
        self.assertGreater(len(fr.split_view(r)),0)

    def test_separation_along_corridor(self):
        a=clip_frame([(300,45),(345,170)])
        loc=fr.choose_regions([a]*4+[clip_frame([320])]*8)
        self.assertTrue(loc.vertical)
        self.assertEqual(loc.hits,4)
        image=cv2.imdecode(np.frombuffer(fr.split_view(loc),dtype=np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(image.shape,(292,480,3))
        self.assertIsNone(fr.choose_regions([clip_frame([(300,45),(342,170),(390,85)])]*6))

    def test_do_not_mix_votes_between_axes(self):
        a=clip_frame([(300,45),(345,170)])
        b=clip_frame([110,330])
        self.assertIsNone(fr.choose_regions([a,b]*2+[clip_frame([110])]*8))
        both=clip_frame([(80,45),(345,170)])
        self.assertFalse(fr.choose_regions([both]*6).vertical)

    def test_alarm_scope(self):
        item=SimpleNamespace(scene="走廊栏杆", support="扶栏踩凳", legs="腿在内侧", evidence="站高扶栏")
        self.assertTrue(fr.should_check(["fence_climb"],True,item))
        self.assertFalse(fr.should_check(["fall","fence_climb"],True,item))
        self.assertFalse(fr.should_check(["fence_climb"],False,item))
        for key,bad in (("legs","看不清"),("legs","大腿搭上顶杆或骑跨"),
                        ("support","踩栏蹬起"),("support","站在长椅或高台扶栏"),
                        ("support","原地蹲起"),("scene","室外围栏")):
            copy=SimpleNamespace(**vars(item))
            setattr(copy,key,bad)
            self.assertFalse(fr.should_check(["fence_climb"],True,copy))
        item.support="站在长椅或高台扶栏"
        item.evidence="靠栏者站在凳子上"
        self.assertTrue(fr.should_check(["fence_climb"],True,item))
        item.legs="大腿搭上顶杆或骑跨"
        self.assertFalse(fr.should_check(["fence_climb"],True,item))

    def test_all_pairs(self):
        for left,right in itertools.product(get_args(fr.Action),repeat=2):
            reason=fr.SeatCheck(left=left,right=right).dismissal()
            self.assertEqual(reason is not None, {left,right} == {"坐在凳椅上","扶栏或探头"})
            vertical=fr.DepthCheck(upper=left,lower=right).dismissal()
            self.assertEqual(vertical is not None,reason is not None)

    def test_no_remote_uri(self):
        p={"messages":[{"content":[{"type":"video_url","video_url":{"url":"https://example.invalid"}}]}]}
        self.assertIsNone(fr.check_payload(p,None))


class DecisionChecks(unittest.IsolatedAsyncioTestCase):
    async def verify(self, response=None, failure=None, spent=0, payload=True,axis="seat_check"):
        client=SimpleNamespace(post=AsyncMock(return_value=response,side_effect=failure))
        with patch.object(fr,"check_payload",return_value=mock_payload(axis) if payload else None):
            start=asyncio.get_running_loop().time()-spent
            reason=await fr.check_seat(client,{},None,start)
        if not payload or spent>42:
            client.post.assert_not_awaited()
        return reason

    async def test_failures_keep_original(self):
        for bad in (answer(finish="length"),answer("invalid","坐在凳椅上"),
                    httpx.Response(200,request=httpx.Request("POST","http://test/"),json={}),
                    httpx.Response(503,request=httpx.Request("POST","http://test/"))):
            self.assertIsNone(await self.verify(bad))
        for err in (TimeoutError(),httpx.ReadTimeout("mock")):
            self.assertIsNone(await self.verify(failure=err))
        self.assertIsNone(await self.verify(answer(),spent=44))
        self.assertIsNone(await self.verify(answer(),payload=False))

    async def test_direction_and_risk(self):
        self.assertTrue((await self.verify(answer())).startswith("左侧"))
        self.assertTrue((await self.verify(answer("坐在凳椅上","扶栏或探头"))).startswith("右侧"))
        self.assertIsNone(await self.verify(answer("登高或跨栏","坐在凳椅上")))
        self.assertIsNone(await self.verify(answer("无法判断","坐在凳椅上")))

    async def test_depth_response_and_schema(self):
        for a,b,expected in (("扶栏或探头","坐在凳椅上","画面上方"),("坐在凳椅上","扶栏或探头","画面下方")):
            result=await self.verify(answer(a,b,vertical=True),axis="depth_check")
            self.assertTrue(result.startswith(expected))
        self.assertIsNone(await self.verify(answer(),axis="depth_check"))
        self.assertIsNone(await self.verify(answer("登高或跨栏","坐在凳椅上",vertical=True),axis="depth_check"))


class PostureChecks(unittest.TestCase):
    def setUp(self):
        self.upright = fr.Trace(.09, .18, .02, .01, .08, 200, 200, 100)
        self.lean = self.upright._replace(head=.38)
        self.rest = self.upright._replace(head=.15, middle=.18, spread=.30)

    def test_multiple_people_and_missing_tracks(self):
        for centers in ([], [120, 350]):
            self.assertIsNone(fr.focus_region([clip_frame(centers)]*12, True))
        self.assertIsNone(fr.profile([None]*9 + [self.lean]*3, False))
        self.assertIsNone(fr.focus_region([clip_frame([180])]*4, False))

    def test_persistent_lean_both_directions(self):
        self.assertIsNone(fr.profile([self.upright]*10 + [self.lean]*2, False))
        for side in (-1, 1):
            posture = self.lean._replace(head=side*.36)
            self.assertEqual(fr.profile([posture]*6, False), "lean")
            pulling = posture._replace(upper=.55)
            self.assertIsNone(fr.profile([pulling]*6, False))
        moving = [self.lean._replace(foot_x=200+i*20) for i in range(6)]
        self.assertIsNone(fr.profile(moving, False))

    def test_ascent_requires_both_head_and_feet(self):
        for side in (-1, 1):
            raised = self.lean._replace(head=side*.28, foot_y=175)
            self.assertEqual(fr.profile([self.upright]*4 + [raised]*4, False), "lift")
            squat = self.upright._replace(size=70)
            self.assertFalse(fr.braced_lift([squat]*4 + [raised._replace(foot_y=200)]*4))
            walk = raised._replace(size=67)
            self.assertFalse(fr.braced_lift([self.upright]*4 + [walk]*4))

    def test_sustained_reach_blocks_rest_check(self):
        self.assertEqual(fr.profile([self.rest]*10, True), "rest")
        reach = self.rest._replace(upper=.46)
        self.assertIsNone(fr.profile([reach]*3 + [self.rest]*7, True))
        self.assertIsNone(fr.profile([self.rest]*3 + [self.upright]*7, True))
        self.assertIsNone(fr.profile([self.rest]*2 + [self.rest._replace(foot_y=140)]*7, True))

    def test_leg_check_cannot_clear_existing_risk(self):
        raised = self.upright._replace(spread=.25)
        self.assertEqual(fr.profile([raised]*6, False), "leg")
        self.assertIsNone(fr.profile([raised]*6, True))

    def test_no_remote_video(self):
        payload = {"messages":[{"content":[{"type":"video_url","video_url":{"url":"https://invalid/"}}]}]}
        self.assertIsNone(fr.focus_input(payload, True, None))


class MotionDecisionChecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clip = {"type":"video_url", "video_url":{"url":"data:video/mp4;base64,eA=="}}
        self.item = SimpleNamespace(scene="走廊栏杆", support="踩栏蹬起", legs="腿在内侧")
        self.good = fr.RestCheck(observation="低头搁脚", support="单脚在地另一脚搭低处",
                                 gesture="低头看手机")

    async def run_check(self, mode, results, verdict="confirmed", codes=None, spent=0):
        start = asyncio.get_running_loop().time() - spent
        with patch.object(fr, "focus_input", return_value=(mode, self.clip)), \
             patch.object(fr, "inspect_action", new=AsyncMock(side_effect=results)) as check:
            decision = await fr.check_action(None, {"model":"test"}, None, start,
                                             codes or ["fence_climb"], True, self.item, verdict)
        return decision, check.await_count

    async def test_scoped_review_and_failure_fallback(self):
        for codes in (["fall"], ["fall","fence_climb"], ["night_wandering"]):
            self.assertEqual(await self.run_check("rest", [self.good], codes=codes), (None, 0))
        self.assertEqual(await self.run_check("rest", [self.good], spent=44), (None, 0))
        for failure in (ValueError(), httpx.ReadTimeout("mock"), TimeoutError()):
            self.assertEqual(await self.run_check("rest", [failure]), (None, 1))
        for support in ("开合窗帘", "扶栏踩凳", "原地蹲起"):
            self.item.support = support
            self.assertEqual(await self.run_check("rest", [self.good]), (None, 0))

    async def test_clear_only_on_agreement(self):
        for support, gesture in itertools.product(get_args(fr.RestCheck.model_fields["support"].annotation),
                                                   get_args(fr.RestCheck.model_fields["gesture"].annotation)):
            item = fr.RestCheck(observation="可见", support=support, gesture=gesture)
            decision, _ = await self.run_check("rest", [item])
            self.assertEqual(decision is not None, support=="单脚在地另一脚搭低处"
                             and gesture in {"低头看手机","手靠近抬起的腿"})
            if decision:
                self.assertEqual(decision[0], "dismissed")
        self.assertEqual(await self.run_check("rest", [self.good], "dismissed"), (None, 0))

    async def test_unknown_and_multiple_views(self):
        benign = fr.LegCheck(evidence="扶靠", action="扶靠或走动")
        risk = fr.LegCheck(evidence="骑跨", action="腿悬空或骑跨")
        self.assertEqual((await self.run_check("motion", [benign, self.good]))[0][0], "dismissed")
        self.assertEqual((await self.run_check("motion", [risk, self.good]))[0][0], "confirmed")
        self.assertEqual(await self.run_check("motion", [benign, TimeoutError()]), (None, 2))
        self.item.legs = "大腿搭上顶杆或骑跨"
        self.assertEqual(await self.run_check("motion", [benign, self.good]), (None, 0))

    async def test_motion_needs_visual_confirmation(self):
        safe = fr.LeanCheck(evidence="蹲起", action="靠栏或锻炼")
        risk = fr.LeanCheck(evidence="外探", action="俯身向栏外探出")
        for mode in ("lean","lift"):
            self.assertEqual(await self.run_check(mode, [safe], "dismissed"), (None, 1))
            self.assertEqual((await self.run_check(mode, [risk], "dismissed"))[0][0], "confirmed")

    async def test_second_request_is_independent(self):
        client = SimpleNamespace(post=AsyncMock(return_value=answer(finish="length")))
        with self.assertRaises(ValueError):
            await fr.inspect_action(client, "test", self.clip, fr.RestCheck, fr.REST_PROMPT)
        parts = [self.clip, {"type":"text", "text":fr.REST_PROMPT}]
        messages = client.post.await_args.kwargs["json"]["messages"]
        self.assertEqual(messages, [{"role":"user","content":parts}])


class APIIntegration(unittest.IsolatedAsyncioTestCase):
    """Replay the actual API result mapping, with model calls mocked."""

    def test_api_compatibility(self):
        import app as candidate
        for codes in (["fence_climb"],["fall"],["night_wandering"],["fall","fence_climb"]):
            schema=candidate.model_request(codes,None,None)["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["required"],codes)
        self.assertEqual(set(candidate.ReviewResult.model_fields), {"alarm_id","passed","reason"})
        self.assertEqual(set(candidate.ReviewResponse.model_fields), {"results"})

    async def test_seat_check_never_creates_alarm(self):
        import app as candidate
        async def predict(support, legs, followup, expected_calls):
            result = {"fence_climb":{"scene":"走廊栏杆","support":support,"legs":legs,"evidence":"原始结论"}}
            choice = {"message":{"content":json.dumps(result)},"finish_reason":"stop"}
            first = httpx.Response(200,request=httpx.Request("POST","http://test/"),json={"choices":[choice]})
            client=SimpleNamespace(post=AsyncMock(side_effect=[first,followup]))
            with patch.object(fr,"check_payload",return_value=mock_payload()):
                out=await candidate.run_model(client,{},["fence_climb"],True)
            self.assertEqual(client.post.await_count,expected_calls)
            return out.results[0].verdict
        for risk in ("大腿搭上顶杆或骑跨","看不清"):
            self.assertEqual(await predict("扶栏踩凳",risk,answer(),1),"confirmed")
        for support in ("原地蹲起","开合窗帘","地面扶靠"):
            self.assertEqual(await predict(support,"腿在内侧",answer(),1),"dismissed")
        for r in (answer("登高或跨栏","坐在凳椅上"),answer(finish="length"),httpx.ReadTimeout("mock")):
            self.assertEqual(await predict("扶栏踩凳","腿在内侧",r,2),"confirmed")
        self.assertEqual(await predict("扶栏踩凳","腿在内侧",answer(),2),"dismissed")


if __name__ == "__main__":
    unittest.main()

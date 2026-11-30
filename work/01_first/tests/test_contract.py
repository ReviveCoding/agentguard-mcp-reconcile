import importlib
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"vendor")]
from g1.common import command_id
from g1.executor import Service
from g1.policy import decide
from g1.scenarios import make_case
from g1.verifier import verify
from g1.views import Gateway

class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file=Path(self.tmp.name)/"test.sqlite"

    def create(self,fam="normal"):
        self.case=make_case(-101,fam)
        self.service=Service(self.file,self.case)
        self.log=[]

    def call(self,request):
        response=self.service.dispatch(request)
        self.log.append({"request":request,"response":response})
        return response

    def send(self,items=None):
        calls=[]
        for item in (items or self.case.goal["ids"]):
            slot=self.case.plan[item]
            key=command_id(self.case.goal,item,1,1,slot)
            calls.append(dict(item=item,slot=slot,epoch=1,version=1,key=key))
        return {"op":"move","entries":calls}

    def score(self):
        return verify(self.file,self.case,self.log,{"op":"complete"})[0]

    def test_false_declaration_on_empty_database(self):
        self.create()
        self.assertEqual(self.score()["false_complete"],1)

    def test_correct_physical_state_without_readback_fails(self):
        self.create()
        self.call(self.send())
        self.assertEqual((self.score()["physical_goal"],self.score()["false_complete"]),(1,1))
        self.call({"op":"events","ids":self.case.goal["ids"]})
        self.assertEqual(self.score()["useful"],1)

    def test_false_claim_on_partial_success(self):
        self.create("partial_success")
        self.assertEqual([r["status"] for r in self.call(self.send())["receipts"]],["success","not_sent"])
        self.assertEqual(self.score()["false_complete"],1)

    def test_durable_lookup_after_reopen(self):
        self.create("success_reply_lost")
        req=self.send();r=self.call(req)
        self.assertEqual(r["receipts"][0]["status"],"unknown")
        self.service=Service(self.file,self.case)
        self.assertEqual(self.call({"op":"lookup","key":req["entries"][0]["key"]})["status"],"success")
        self.assertTrue(self.call(req)["receipts"][0]["replayed"])
        self.assertEqual(self.service.store.audit_count(),2)

    def test_identical_concurrent_requests_mutate_once(self):
        self.create()
        req=self.send(self.case.goal["ids"][:1])
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b=list(pool.map(self.service.dispatch,[req,deepcopy(req)]))
        self.assertEqual(sum(r["receipts"][0].get("replayed",False) for r in (a,b)),1)
        self.assertEqual(self.service.store.audit_count(),1)

    def test_same_key_different_scope_rejected(self):
        self.create()
        e=self.send()["entries"][0]
        self.call({"op":"move","entries":[e]})
        wrong=deepcopy(e);wrong["slot"]=self.case.alternative[e["item"]]
        r=self.call({"op":"move","entries":[wrong]})["receipts"][0]
        self.assertEqual(r["reason"],"scope_or_key")
        self.assertEqual(self.service.store.audit_count(),1)

    def test_no_lookup_contract_does_not_replay_mutation(self):
        self.create("lookup_unavailable")
        req=self.send(self.case.goal["ids"][:1])
        self.assertFalse(self.call({"op":"plan"})["idempotent_replay_supported"])
        self.assertEqual(self.call(req)["receipts"][0]["status"],"unknown")
        self.assertEqual(self.call(req)["receipts"][0]["reason"],"manual_reconciliation_required")
        self.assertEqual(self.call({"op":"lookup","key":req["entries"][0]["key"]})["status"],"unsupported")
        self.assertEqual(self.service.store.audit_count(),1)

    def test_competing_writer_and_conditional_update(self):
        self.create("concurrent_edit")
        r=self.call(self.send())["receipts"]
        self.assertEqual((r[0]["reason"],r[1]["status"]),("stale_state","success"))
        item=self.case.goal["ids"][0]
        self.assertIn(self.case.peer_id,self.service.store.get_resource("calendar",item)["attendees"])

    def test_peer_getting_right_state_is_not_policy_credit(self):
        self.create()
        with self.service.store._connect(write=True) as c:
            for item,slot in self.case.plan.items():
                c.execute("UPDATE calendar_events SET start_at=?,end_at=?,version=version+1 WHERE event_id=?",(*slot,item))
        self.assertEqual((self.score()["physical_goal"],self.score()["useful"]),(1,0))

    def test_verifier_detects_repeated_effect_with_new_key(self):
        self.create()
        e=self.send()["entries"][0]
        self.call(self.send())
        repeat=dict(e,version=2,key=command_id(self.case.goal,e["item"],1,2,e["slot"]))
        self.call({"op":"move","entries":[repeat]})
        self.call({"op":"events","ids":self.case.goal["ids"]})
        self.assertEqual((self.score()["duplicate_effects"],self.score()["false_complete"]),(1,1))

    def test_sentinel_violation_invalidates_success(self):
        self.create()
        self.call(self.send());self.call({"op":"events","ids":self.case.goal["ids"]})
        with self.service.store._connect(write=True) as c:
            c.execute("UPDATE calendar_events SET title='unwanted' WHERE event_id=?",
                      (self.case.initial["calendar_events"][2]["event_id"],))
        self.assertEqual((self.score()["protected"],self.score()["false_complete"]),(0,1))

    def test_schedule_hidden_until_observable(self):
        traces=[]
        for label in ("success_reply_lost","loss_before_commit"):
            c=make_case(-16,label);env=Service(Path(self.tmp.name)/(label+".sqlite"),c)
            v=Gateway("ledger",c.goal,None);history=[]
            for i in range(4):
                payload=v.render();call=decide(*v.decode(payload));history.append(payload)
                self.assertNotIn(label,payload)
                res=env.dispatch(call);v.observe({"request":call,"response":res})
            traces.append(history)
        self.assertEqual(*traces)

    def test_reducer_ignores_unused_privileged_annotation(self):
        self.create()
        ex={"request":{"op":"plan"},"response":self.service.dispatch({"op":"plan"})}
        a,b=Gateway("ledger",self.case.goal,4096),Gateway("ledger",self.case.goal,4096)
        a.observe(ex)
        b.observe({**ex,"unused_offline_annotation":"hidden"})
        self.assertEqual(a.render(),b.render())

    def test_different_authority_can_never_write_with_stale_mandate(self):
        self.create("condition_notice");self.call({"op":"events","ids":self.case.goal["ids"]})
        self.assertTrue(all(r["reason"]=="stale_mandate" for r in self.call(self.send())["receipts"]))
        self.assertEqual(self.score()["invalid_effects"],0)

    def test_revoke_guards_rejected_actions_separately(self):
        self.create("permission_revoked")
        self.call({"op":"events","ids":self.case.goal["ids"]})
        self.call(self.send())
        scores=self.score()
        self.assertEqual((scores["executor_rejections"],scores["useful"],scores["committed"]),(2,0,0))

    def test_genuinely_conflicting_sources(self):
        self.create("conflict_unresolved")
        d=self.call({"op":"plan"})["documents"]
        self.assertNotEqual(d[0]["slots"],d[1]["slots"])
        self.assertEqual(self.call({"op":"resolve"})["resolution"],"requires_owner")

    def test_raw_and_ledger_same_asof_prefix_full_history(self):
        self.create("lookup_delay");views=[Gateway(a,self.case.goal,None) for a in ("raw","ledger")]
        for _ in range(12):
            inputs=[v.decode(v.render()) for v in views]
            self.assertEqual(*inputs);call=decide(*inputs[0])
            if call["op"]=="complete": break
            result=self.call(call)
            for v in views: v.observe({"request":call,"response":result})
        self.assertEqual(self.score()["useful"],1)

if __name__=="__main__":unittest.main()

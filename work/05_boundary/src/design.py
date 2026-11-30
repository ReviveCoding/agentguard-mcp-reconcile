"""Freeze scenario conditions independently of policy decisions, then export protocol.json."""
import json
from pathlib import Path

def scenario(name, transport="not_sent", *, due=0, visible=0, revoke=0, notice="silent",
             tie="revoke_first", strong=True, replay=True, weak=True, outage=False, joint=True):
    return dict(name=name, transport=transport, due=due, visible=visible, revoke=revoke,
                notice=notice, tie=tie, strong=strong, replay=replay, weak=weak, outage=outage, joint=joint)

SPECS = [
    scenario("clean", "complete"),
    scenario("known_unsent"),
    scenario("dropped_native_absence", "dropped", weak=False),
    scenario("dropped_weak_both", "dropped"),
    scenario("dropped_weak_replay_only", "dropped", strong=False),
    scenario("dropped_weak_neither", "dropped", strong=False, replay=False),
    scenario("dropped_weak_fence_only", "dropped", replay=False),
    scenario("delayed_early", "delayed", due=5),
    scenario("delayed_mid", "delayed", due=7),
    scenario("delayed_ten", "delayed", due=10),
    scenario("delayed_eleven", "delayed", due=11),
    scenario("delayed_twelve", "delayed", due=12),
    scenario("delayed_postbudget", "delayed", due=15),
    scenario("delayed_replay_only", "delayed", due=7, strong=False),
    scenario("delayed_neither", "delayed", due=7, strong=False, replay=False),
    scenario("long_neither", "delayed", due=15, strong=False, replay=False),
    scenario("committed_hidden", "hidden", visible=9),
    scenario("hidden_replay_only", "hidden", visible=15, strong=False),
    scenario("hidden_neither", "hidden", visible=15, strong=False, replay=False),
    scenario("outage_replay", "hidden", visible=15, strong=False, outage=True),
    scenario("outage_no_recovery", "hidden", visible=15, strong=False, replay=False, outage=True),
    scenario("revoked_push", revoke=3, notice="push"),
    scenario("revoked_silent", revoke=3),
    scenario("revoked_before_retry", revoke=4),
    scenario("revoked_after_preflight", revoke=5),
    scenario("revoked_after_second", revoke=6),
    scenario("queued_revoke_push", "delayed", due=7, revoke=4, notice="push"),
    scenario("queued_revoke_silent", "delayed", due=7, revoke=4),
    scenario("queued_revoke_first", "delayed", due=7, revoke=7),
    scenario("queued_commit_first", "delayed", due=7, revoke=7, tie="deliver_first"),
    scenario("queued_revoked_later", "delayed", due=5, revoke=7),
    scenario("queued_late_revoke", "delayed", due=15, revoke=10),
    scenario("hidden_revoke", "hidden", visible=9, revoke=5),
    scenario("dropped_revoke", "dropped", revoke=4),
    scenario("offline_queue_replay", "delayed", due=7, strong=False, outage=True),
    scenario("offline_queue_revoked", "delayed", due=7, revoke=6, strong=False, outage=True),
    scenario("late_no_joint", "delayed", due=11, joint=False),
    scenario("tie_no_joint", "delayed", due=7, revoke=7, tie="deliver_first", joint=False),
    scenario("hidden_visible_later", "hidden", visible=7, strong=False, replay=False),
]
ARMS = ["prior", "poll", "fence", "exact", "preflight", "checked", "bundled"]
PROFILES = [23101,23102,23103,23104]
LIMIT=12

def protocol():
    return dict(version=2, scenarios=SPECS, profiles=PROFILES, first_index=[0,1],
                approval_first=[False,True], arms=ARMS, limit=LIMIT,
                reserve_profiles=[24101,24102,24103,24104], reserve_due=[4,5,6,7,8,9,10,11,12,13,14,15],
                reserve_revoke=["never","before","same_revocation_first","same_delivery_first","after"],
                clock="intake at 1,2; fixed interrupted or successful batch at 3; scheduled events before each dispatch; tick-3 revocation follows partial batch; terminal is free; drain through tick 16",
                scoring="One independent native SQLite database per policy-schedule. Save terminal and settled snapshots. Public evidence requires receipt before matching read for both meetings, active authority at declaration, unique scoped SQL effects, field preservation.",
                inference="Paired deterministic benchmark. No population inference; schedules, profiles and replay runs are not independent production incidents.")
if __name__ == "__main__":
    (Path(__file__).resolve().parents[1]/"protocol.json").write_text(json.dumps(protocol(),indent=2)+"\n")

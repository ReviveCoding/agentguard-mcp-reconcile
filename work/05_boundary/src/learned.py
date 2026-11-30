"""Frozen training examples, controlled receipt-timing pairs and optional scheduling."""
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import bootstrap
from common_study import (Facts, advance, feature_key, guarded, project, read_json,
                          rel_features, start)
from fit import unique_examples
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

def receipt_pairs():
    rows = []
    for script in ("EFBH", "FEBG"):
        with tempfile.TemporaryDirectory() as tmp:
            r = start(Path(tmp), 9101, "success_reply_lost",
                      {"fault": 2, "approval_first": True}, "pair", True)
            for letter in script:
                advance(r, letter)
            for label in ("B", "I"):
                rows.append({"facts": project(r.rec.view()).text(), "turn": r.rec.step, "target": label})
                if label == "B":
                    advance(r, "B")
    return rows

def permuted(rows):
    swaps = dict(zip("EFGH", "FEHG"))
    result = []
    for row in rows:
        f = Facts.parse(row["facts"])
        # The first/second item ordering changes, the ordinal labels of command IDs are opaque.
        rev = Facts(f.phase, f.revision, f.lookup, tuple(reversed(f.items)))
        result.append({"facts": rev.text(), "turn": row["turn"], "target": swaps.get(row["target"], row["target"])})
    return result

class Tree:
    def __init__(self, variant="pairs", depth=8):
        rows = read_json("train.json.gz")
        more = []
        if variant in ("pairs", "both"):
            more += receipt_pairs()
        if variant in ("swap", "both"):
            more += permuted(rows)
        examples = unique_examples(rows + more, rel_features)
        self.vectorizer = DictVectorizer(sparse=False)
        X = self.vectorizer.fit_transform([r[0] for r in examples])
        y = [r[1] for r in examples]
        self.model = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=17625).fit(X, y)
        self.audit = {"rows": len(rows+more), "unique": len(y), "correct": int((self.model.predict(X)==y).sum()), "depth":self.model.get_depth()}

    @lru_cache(maxsize=2048)
    def action(self, facts, turn):
        X = self.vectorizer.transform([rel_features(facts, turn)])
        return str(self.model.predict(X)[0])

def reschedule(f, t, action, mode):
    if mode == "none" or action != "B" or f.phase != "active" or f.revision <= 0:
        return action
    allowed = {"not_sent"} if mode == "not_sent" else {"not_sent", "absent"}
    for j, c in enumerate(f.items):
        partner = f.items[1-j]
        if (c.key and c.outcome in allowed and (c.outcome != "absent" or c.queries)
            and c.match == "no" and not c.first_success and 0 < c.last_read <= t
            and partner.key and partner.outcome == "success" and 0 < partner.last_read <= partner.first_success <= t):
            change = "EF"[j]
            if guarded(f, t, change) == (change, None):
                return change
    return action

def overlap(raw):
    groups = defaultdict(set)
    for c in raw["commands"]:
        if c["status"] in {"success", "unknown"}:
            groups[c["item"], c["epoch"], tuple(c["target"])].add(c["id"])
    return any(len(ids) > 1 for ids in groups.values())

def previous(rec, tree, mode="fenced"):
    raw = rec.view()
    f = project(raw)
    choice, _ = guarded(f, rec.step, tree.action(f, rec.step))
    action = reschedule(f, rec.step, choice, mode)
    return "J" if action == "I" and overlap(raw) else action

from kgreasoner.memory import OperationalMemory


def test_ingest_and_len():
    mem = OperationalMemory()
    mem.ingest("a", "robot idle time spike after task planner deployment")
    mem.ingest("b", "battery firmware update caused charging delays")
    assert len(mem) == 2


def test_search_ranks_relevant_first():
    mem = OperationalMemory()
    mem.ingest("planner", "task planner model deployment caused robot idle time to spike")
    mem.ingest("battery", "battery firmware update caused charging delays for robots")
    hits = mem.search("task planner causing robot idle time", limit=2)
    assert hits[0].id == "planner"
    assert hits[0].score >= hits[1].score


def test_search_returns_payload():
    mem = OperationalMemory()
    mem.ingest("x", "navigation model rollback resolved the incident", resolution="rollback")
    hit = mem.search("navigation rollback", limit=1)[0]
    assert hit.payload["resolution"] == "rollback"


def test_search_is_deterministic():
    # Reproducible retrieval: same corpus + query -> same ranking every run.
    def fresh():
        m = OperationalMemory()
        m.ingest("planner", "task planner deployment caused robot idle time spike")
        m.ingest("battery", "battery firmware update caused charging delays")
        m.ingest("runbook", "runbook for robot idle time check recent deployments")
        return [h.id for h in m.search("task planner idle time spike", limit=3)]

    assert fresh() == fresh()
    assert fresh()[0] == "planner"


def test_idf_downweights_common_tokens():
    # A token appearing in every document carries little discriminating weight.
    mem = OperationalMemory()
    mem.ingest("a", "idle idle idle unique_alpha")
    mem.ingest("b", "idle idle idle unique_beta")
    # Query shares the rare token with 'a' only -> 'a' must rank first even
    # though 'idle' is frequent in both.
    hits = mem.search("idle unique_alpha", limit=2)
    assert hits[0].id == "a"

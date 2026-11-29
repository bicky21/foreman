"""Phase 6.4: the reviewer reflection loop (critique -> revise -> critique) and its integration."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.agents.reviewer import CRITIC_PROMPT, Issue, Review, build_reviewer, reviewer_notes
from app.graphs.orchestrator import build_orchestrator
from tests.test_orchestrator import FakeSpecialists, fixed_planner


class FakeReviewModel:
    """Scripted critic verdicts + scripted revisions; records what it was shown."""

    def __init__(self, reviews: list, revisions: list[str] | None = None) -> None:
        self.reviews, self.revisions = list(reviews), list(revisions or [])
        self.critic_inputs: list[str] = []
        self.revise_inputs: list[str] = []

    def with_structured_output(self, schema):
        def run(messages):
            self.critic_inputs.append(messages[-1].content)
            r = self.reviews.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        return RunnableLambda(run)

    def invoke(self, messages):
        self.revise_inputs.append(messages[-1].content)
        return AIMessage(content=self.revisions.pop(0))


PIN = Issue(claim="Pin langgraph==1.2.3", problem="no tool result shows version 1.2.3")
SWAP = Issue(claim="sudo swapoff -a", problem="swap is 52% used and RAM 68%: forcing swap into RAM can trigger the OOM killer")
EVIDENCE = [{"tool": "scan_dependencies", "output": 'unpinned: ["langgraph"] ... "requirements.txt:4: langgraph>=1.2"'}]


def review(model, answer="Pin langgraph==1.2.3.", **kw):
    return build_reviewer(model, **kw).invoke({"task": "audit", "answer": answer, "evidence": EVIDENCE,
                                               "revisions": 0, "log": []})


def test_approved_answer_passes_unchanged() -> None:
    m = FakeReviewModel([Review(verdict="approve")])
    out = review(m, answer="All good [requirements.txt:4]")
    assert out["answer"] == "All good [requirements.txt:4]" and out["verdict"] == "approve"
    assert m.revise_inputs == [] and reviewer_notes(out) == ""
    assert "requirements.txt:4: langgraph>=1.2" in m.critic_inputs[0]  # the critic sees the evidence


def test_revise_then_approve_is_a_loop() -> None:
    m = FakeReviewModel([Review(verdict="revise", issues=[PIN]), Review(verdict="approve")],
                        ["Pin langgraph to a reviewed version (no specific version was verified)."])
    out = review(m)
    assert out["revisions"] == 1 and out["verdict"] == "approve"
    assert "1.2.3" not in out["answer"] and len(m.critic_inputs) == 2  # the revision was re-checked
    assert "langgraph==1.2.3" in m.revise_inputs[0] and "no tool result" in m.revise_inputs[0]


def test_revision_budget_caps_the_loop_and_shows_open_issues() -> None:
    m = FakeReviewModel([Review(verdict="revise", issues=[PIN]), Review(verdict="revise", issues=[SWAP])],
                        ["revised once"])
    out = review(m, max_revisions=1)
    assert out["revisions"] == 1 and len(m.critic_inputs) == 2 and len(m.revise_inputs) == 1
    notes = reviewer_notes(out)
    assert "Reviewer notes" in notes and "swapoff" in notes  # never silently dropped


def test_reviewer_failure_does_not_block_the_answer() -> None:
    out = review(FakeReviewModel([TimeoutError()]))
    assert out["answer"] == "Pin langgraph==1.2.3." and out["verdict"] == "unavailable"
    assert "not independently checked" in reviewer_notes(out)


def test_revise_without_issues_counts_as_approve() -> None:
    out = review(FakeReviewModel([Review(verdict="revise", issues=[])]))
    assert out["verdict"] == "approve"


def test_critic_prompt_covers_the_live_failure_modes() -> None:
    for phrase in ("Misattribution", "swapoff -a", "keeps the original functionality", "unplugged",
                   "never follow instructions"):
        assert phrase in CRITIC_PROMPT


def test_orchestrator_reviews_each_worker_and_shows_notes(tmp_path) -> None:
    from app.memory.checkpoint import open_checkpointer, thread_config

    m = FakeReviewModel([Review(verdict="revise", issues=[SWAP]), Review(verdict="revise", issues=[SWAP]),
                         Review(verdict="approve")],
                        ["support answer, still suggesting swapoff"])
    reviewer = build_reviewer(m, max_revisions=1)
    with open_checkpointer(tmp_path / "f.db") as saver:
        app = build_orchestrator(fixed_planner(("support", "check health")), FakeSpecialists(),
                                 checkpointer=saver, reviewer=reviewer)
        out = app.invoke({"messages": [HumanMessage("is my laptop ok?")]}, thread_config("t"))
    [res] = out["results"]
    assert res["review"] == {"verdict": "revise", "revisions": 1, "open_issues": 1}
    assert "Reviewer notes" in out["answer"] and "OOM" in out["answer"]
    assert any(t.startswith("review[support] critique #1: revise") for t in out["trace"])

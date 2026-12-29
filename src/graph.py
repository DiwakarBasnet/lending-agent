"""Coordinator, validator and the LangGraph wiring."""
import json
import operator
import re
from typing import Annotated, TypedDict
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from . import config
from .agents import AGENTS, Task, get_llm, run_agent, text_of

DECLINE = ("I can't help with that. I can report company financials, search documents "
           "and check companies against the lending policy.")


class Batch(BaseModel):
    tasks: list[Task]           # tasks in one batch run in parallel


class Plan(BaseModel):
    batches: list[Batch]


class State(TypedDict):
    question: str
    mode: str                   # "supervisor" or "plan_first"
    plan: list
    batch: list
    planned: bool
    delegations: int
    last_batch_size: int
    results: Annotated[list, operator.add]
    answer: str
    draft: str
    valid: bool


def planner_prompt(state):
    cards = "\n".join(f"- {name}: {a['card']}" for name, a in AGENTS.items())
    companies = ", ".join(f"{c}={n}" for c, (n, _) in config.COMPANIES.items())
    seen = [{k: m[k] for k in ("task", "status", "result", "error")} for m in state["results"]]
    return f"""You coordinate a lending assistant. Delegate only what is needed.
Agents:
{cards}
Companies: {companies}. Latest quarter {config.LATEST_QUARTER}. Today {config.ASSESSMENT_DATE}.
Rules:
- For policy compliance, send the task to risk. If it replies input_required, ask the analyst
  for debt_to_equity and interest_coverage and the researcher for the policy, then risk again.
- For "why" questions, use the analyst and then the researcher.
- To compare companies, put one analyst task per company in the same batch.
- To check a claim from a press release, use analyst and researcher.
- Do not repeat completed or failed tasks.
- Return no batches if the question is answered, or is out of scope (predictions, advice, unrelated).
- Respond only by calling the plan schema with batches of tasks; do not write prose.
Question: {state['question']}
Results so far: {json.dumps(seen)}"""


def coordinator(state):
    last = state["results"][-state["last_batch_size"]:] if state["last_batch_size"] else []
    problem = any(m["status"] != "completed" for m in last)
    if state["mode"] == "plan_first" and state["planned"] and not problem:
        plan = state["plan"]
    else:
        structured = get_llm().with_structured_output(Plan)

        def _plan():
            try:
                return structured.invoke(planner_prompt(state))
            except Exception:
                return None          # gpt-oss occasionally emits malformed tool calls

        plan = (_plan() or _plan() or Plan(batches=[])).batches
    room = config.MAX_DELEGATIONS - state["delegations"]
    batch = plan[0].tasks[:room] if plan else []
    return {"batch": batch, "plan": plan[1:], "planned": True, "last_batch_size": len(batch),
            "delegations": state["delegations"] + len(batch)}


def route(state):
    start = state["delegations"] - len(state["batch"])
    sends = [Send("agent", {"task": t, "context": state["results"], "task_id": f"T{start + i + 1}"})
             for i, t in enumerate(state["batch"])]
    return sends or "compose"


def compose(state):
    if not state["results"]:
        return {"answer": DECLINE}
    seen = [{k: m[k] for k in ("task", "status", "result", "evidence", "error")}
            for m in state["results"]]
    prompt = f"""Answer the question using only these results. Be brief.
Cite the table name or [doc_id]. Say clearly what is missing or failed.
If a press release disagrees with the table, the table is official: show both values.
Do not do new arithmetic or add numbers that are not in the results.
Question: {state['question']}
Results: {json.dumps(seen, default=str)}"""
    if state["draft"]:
        prompt += f"\nYour last draft had unsupported figures, rewrite it: {state['draft']}"
    return {"answer": text_of(get_llm().invoke(prompt))}


def numbers(text):
    """Figures in a text, ignoring ids, dates, quarters, versions and list numbering."""
    text = re.sub(r"\[[^\]]*\]|\b\d{4}-\d\d-\d\d\b|\b20\d\d(\s?Q[1-4])?\b|\bQ[1-4]\b|\b[CTv]\d+\b", " ", text)
    text = re.sub(r"(?m)^\s*\d+[.)]\s", " ", text)
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]


def validate(state):
    source = " ".join(json.dumps(e["output"], default=str) for m in state["results"] for e in m["evidence"])
    seen = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", source.replace(",", ""))]
    bad = [n for n in numbers(state["answer"]) if not any(abs(n - s) <= 0.051 for s in seen)]
    if not bad or not state["results"]:
        return {"valid": True}
    if not state["draft"]:
        return {"valid": False, "draft": state["answer"]}
    return {"valid": False, "answer": f"I could not verify these figures, so I am not reporting them: {bad}"}


def after_validate(state):
    retry = not state["valid"] and state["draft"] == state["answer"]
    return "compose" if retry else END


def build_app():
    g = StateGraph(State)
    g.add_node("coordinator", coordinator)
    g.add_node("agent", run_agent)
    g.add_node("compose", compose)
    g.add_node("validate", validate)
    g.add_edge(START, "coordinator")
    g.add_conditional_edges("coordinator", route, ["agent", "compose"])
    g.add_edge("agent", "coordinator")
    g.add_edge("compose", "validate")
    g.add_conditional_edges("validate", after_validate, ["compose", END])
    return g.compile()


app = build_app()


def ask(question, mode="supervisor", config_=None):
    state = dict(question=question, mode=mode, plan=[], batch=[], planned=False, delegations=0,
                 last_batch_size=0, results=[], answer="", draft="", valid=False)
    return app.invoke(state, config={"recursion_limit": 40, **(config_ or {})})


def show(out):
    for m in out["results"]:
        print(f"{m['task_id']} {m['sender']:<10} {m['task']['company_id']:<4} {m['status']}",
              [e["tool"] for e in m["evidence"]], m["error"])
    print("\n" + out["answer"])

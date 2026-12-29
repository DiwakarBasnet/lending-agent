"""Run the test set and log metrics to MLflow."""
import json
import time
from .agents import get_llm, text_of
from .graph import ask, numbers


def tool_calls(out):
    return [e for m in out["results"] for e in m["evidence"]]


def judge(out):
    """LLM judge: 1 if every claim is supported by the evidence, else 0."""
    if not out["results"]:
        return 1.0
    reply = text_of(get_llm().invoke(
        "Reply only YES or NO. Is every claim in the answer supported by the evidence?\n"
        f"Answer: {out['answer']}\nEvidence: {json.dumps(tool_calls(out), default=str)}"))
    return float(reply.strip().upper().startswith("YES"))


def score(case, out):
    answer = out["answer"].lower()
    found = numbers(out["answer"])
    correct = (all(any(abs(n - f) <= 0.051 for f in found) for n in case.get("numbers", []))
               and all(t.lower() in answer for t in case.get("text", [])))
    calls = tool_calls(out)
    used_tools = {c["tool"] for c in calls}
    args_ok = [any(c["tool"] == want["tool"] and all(c["args"].get(k) == v for k, v in want["args"].items())
                   for c in calls) for want in case.get("args", [])]
    agents = {m["sender"] for m in out["results"]}
    handoffs = [m["status"] != "failed" for m in out["results"]]
    sources = json.dumps([c["output"] for c in calls], default=str)

    def mean(values):
        return sum(values) / len(values) if values else None

    return {
        "correctness": float(correct),
        "routing": float(agents == set(case["agents"])),
        "tool_selection": float(used_tools == set(case["tools"])),
        "argument_accuracy": mean(args_ok),
        "tool_success": mean([c["ok"] for c in calls]),
        "handoff_success": mean(handoffs),
        "source_recall": mean([s in sources for s in case.get("sources", [])]),
        "groundedness": judge(out),
        "task_completion": float(correct and out["valid"]),
    }


def run(cases, mode):
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    rows = []
    for case in cases:
        usage = UsageMetadataCallbackHandler()
        start = time.time()
        try:
            out = ask(case["question"], mode, {"callbacks": [usage]})
            row = score(case, out)
            row.update(answer=out["answer"], path=" > ".join(m["sender"] for m in out["results"]))
        except Exception as exc:
            row = {"correctness": 0.0, "task_completion": 0.0, "answer": f"ERROR: {exc}", "path": ""}
        row.update(id=case["id"], mode=mode, latency_s=round(time.time() - start, 1),
                   tokens=sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values()))
        rows.append(row)
    return rows


def summarise(rows):
    keys = ["task_completion", "correctness", "routing", "tool_selection", "argument_accuracy",
            "tool_success", "handoff_success", "source_recall", "groundedness", "latency_s", "tokens"]
    result = {}
    for k in keys:
        values = [r[k] for r in rows if r.get(k) is not None]
        if values:
            result[k] = sum(values) / len(values)
    return result

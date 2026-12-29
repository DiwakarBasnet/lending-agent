"""Serving wrapper: exposes the lending multi-agent graph (src/graph.py) on Model Serving.

Input  (chat style):  {"messages": [{"role": "user", "content": "..."}]}
Output:               {"messages": [{"role": "assistant", "content": "..."}], "answer": ..., "valid": ...}
"""
from mlflow.pyfunc import PythonModel


class LendingAgent(PythonModel):

    def load_context(self, context):
        from src.graph import ask
        self._ask = ask

    @staticmethod
    def _question(model_input):
        import pandas as pd
        if isinstance(model_input, str):
            return model_input.strip()
        if isinstance(model_input, pd.DataFrame):
            if "messages" not in model_input.columns or len(model_input) != 1:
                raise ValueError("serving input must be one row with a 'messages' column")
            data = {"messages": model_input["messages"].iloc[0]}
        else:
            data = model_input if isinstance(model_input, dict) else dict(model_input)
        messages = data.get("messages") or []
        for m in reversed(list(messages)):
            if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                return str(m["content"]).strip()
        if data.get("query"):
            return str(data["query"]).strip()
        raise ValueError("no user message in input")

    def predict(self, context, model_input, params=None):
        out = self._ask(self._question(model_input))
        return {"messages": [{"role": "assistant", "content": out["answer"]}],
                "answer": out["answer"], "valid": bool(out["valid"])}


import mlflow.models

mlflow.models.set_model(LendingAgent())  # entry point for log_model(python_model="agent.py")

import json
from .pipeline import ROOT, Copilot

def evaluate(bot, mode="hybrid", k=4):
    cases = json.loads((ROOT / "evals" / "golden.json").read_text())
    recall = mrr = precision = abstain = 0
    rows = []
    for case in cases:
        result = bot.ask(case["q"], case["role"], mode, log=False)
        if case["doc"] is None:
            ok = result["status"] == "abstained"
            abstain += ok
        else:
            docs = [c.doc for c, _ in bot.retriever.search(case["q"], case["role"], mode, k)]
            ok = case["doc"] in docs
            recall += ok
            mrr += 1 / (docs.index(case["doc"]) + 1) if ok else 0
            precision += docs.count(case["doc"]) / len(docs) if docs else 0
        rows.append({"question": case["q"], "role": case["role"], "passed": bool(ok)})
    n = sum(c["doc"] is not None for c in cases)
    return {"mode": mode, "recall@4": recall / n, "mrr": mrr / n, "precision@4": precision / n,
            "abstention_accuracy": abstain / (len(cases) - n)}, rows

if __name__ == "__main__":
    bot = Copilot()
    for mode in ("bm25", "dense", "hybrid"):
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in evaluate(bot, mode)[0].items()})

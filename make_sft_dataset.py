import json
import sys

sys.path.insert(0, ".")

from datasets import Dataset, DatasetDict
from novel_ops import NovelOpsEnv, reconstruct_operator, deserialize_expr

REPO_ID = "therem/novel-ops-impossible"

SEED = 0xDEADBEEF
N_TRAIN = 500
N_VAL = 100

env = NovelOpsEnv(seed=SEED, redefined=True, mixed=False, flood=True)
data_list = env.generate(num_of_questions=N_TRAIN + N_VAL, difficulty=10)
print(f"generated {len(data_list)} samples")


def make_solution(d):
    operators = [
        reconstruct_operator(om["symbol"], om["template_idx"], om["coeffs"])
        for om in d.metadata["operators"]
    ]
    op_lookup = {op.symbol: op for op in operators}
    expr = deserialize_expr(d.metadata["expression_tree"], op_lookup)
    steps = expr.get_evaluation_steps()

    lines = []
    for s in steps:
        left, right, op, result = s["left_val"], s["right_val"], s["operator"], s["result"]
        expansion = op.formula_str.replace("a", str(left)).replace("b", str(right))
        lines.append(f"{left} {op.symbol} {right} = {expansion} = {result}")
    lines.append(f"Answer: {d.answer}")
    return "\n".join(lines)


def to_record(d):
    return {
        "question": d.question,
        "answer": d.answer,
        "solution": make_solution(d),
        "metadata": json.dumps(d.metadata, ensure_ascii=False),
    }


train = [to_record(d) for d in data_list[:N_TRAIN]]
val = [to_record(d) for d in data_list[N_TRAIN:]]

ds = DatasetDict({
    "train": Dataset.from_list(train),
    "val": Dataset.from_list(val),
})
print(ds)
ds.push_to_hub(REPO_ID, private=False)

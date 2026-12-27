"""The extraction contract, defined once. The prompt and the checker are both built from CONTRACT."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract, optional feedback, and last the line MESSAGE: <text>."""
    parts = ["Write only valid JSON following this contract:", json.dumps(CONTRACT)]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def parse(raw):
    """Strict json.loads. No repairing: a reply wrapped in a code fence is a parse failure."""
    obj = json.loads(raw)                       # json.JSONDecodeError is a ValueError
    if not isinstance(obj, dict):
        raise ValueError("reply is valid JSON but not a JSON object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    """Return the list of problems: missing keys, wrong types, values outside the allowed list."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule.get("nullable"):
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be of type %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems

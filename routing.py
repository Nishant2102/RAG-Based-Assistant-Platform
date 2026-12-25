"""Small, deterministic tools that run without loading any model weights."""
import ast
import math
import operator
import re

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.UAdd: operator.pos, ast.USub: operator.neg}
GLOSSARY = {
    "gpu": "Graphics processing unit, a processor designed for parallel computation.",
    "vram": "Video memory used by a GPU to store data such as textures and model weights.",
    "ram": "Random access memory, temporary working storage for active programs.",
    "rag": "Retrieval-augmented generation uses retrieved passages to inform a model's answer.",
    "faiss": "A library for efficient similarity search over dense vectors.",
    "oled": "A display technology whose organic light-emitting pixels produce their own light.",
    "ev": "An electric vehicle uses one or more electric motors for propulsion.",
}


def expression(query):
    raw = re.sub(r"^(?:calculate|compute|what is|evaluate)\s+", "", query.strip(), flags=re.I)
    raw = raw.rstrip(" ?=").strip()
    if re.fullmatch(r"[0-9.()+*/ \t-]{1,120}", raw) and re.search(r"\d\s*\)*\s*[+*/-]", raw):
        return raw


def route_query(query):
    if re.match(r"^\s*define\s+\S", query, re.I):
        return "dictionary"
    if expression(query):
        return "calculator"
    return "number_theory" if re.search(r"\d", query) else "rag_llm"


def use_calculator(query):
    def visit(node, depth=0):
        if depth > 16:
            raise ValueError
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = OPS[type(node.op)](visit(node.operand, depth + 1))
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            value = OPS[type(node.op)](visit(node.left, depth + 1), visit(node.right, depth + 1))
        else:
            raise ValueError
        if not math.isfinite(value) or abs(value) > 1e15:
            raise ValueError
        return value

    try:
        return str(visit(ast.parse(expression(query) or "", mode="eval").body))
    except ZeroDivisionError:
        return "Cannot divide by zero."
    except (ValueError, SyntaxError, OverflowError):
        return "Use a short arithmetic expression with +, -, * or /."


def define_term(query):
    term = re.sub(r"^\s*define\s+", "", query, flags=re.I).lower().strip(" ?.!")
    return GLOSSARY.get(term, "Unknown term. Available terms include " + ", ".join(sorted(GLOSSARY)) + ".")

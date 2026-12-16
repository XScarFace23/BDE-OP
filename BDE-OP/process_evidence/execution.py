"""Deterministic workflow-net semantics for cleaned, block-structured BPMN.

Markings preserve choices, concurrent tokens and loop iterations. We never use
global event-pair bans to approximate XOR, AND or loops.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Transition:
    id: str
    label: str | None
    inputs: tuple
    outputs: tuple
    scope: tuple = ()


class ExecutionNet:
    def __init__(self, tree):
        self.transitions = []
        self.place_count = 0
        self.start = self.place()
        self.end = self.place()
        self.compile(tree, self.start, self.end, "tree:0", ())
        self.activities = [dict(id=t.id, label=t.label, scope=list(t.scope))
                           for t in self.transitions if t.label is not None]
        self.by_id = {t.id: t for t in self.transitions}
        self.initial = tuple(1 if p == self.start else 0 for p in range(self.place_count))
        self.final = tuple(1 if p == self.end else 0 for p in range(self.place_count))

    def place(self):
        result = self.place_count
        self.place_count += 1
        return result

    def add(self, tid, label, inputs, outputs, scope):
        self.transitions.append(Transition(tid, label, tuple(inputs), tuple(outputs), tuple(scope)))

    def compile(self, node, start, end, path, scope):
        children = node.get("children", [])
        op = node.get("operator")
        if not children:
            if op:
                raise ValueError("Empty operator in execution tree")
            self.add(path, node.get("label"), [start], [end], scope)
        elif op == "sequence":
            places = [start] + [self.place() for _ in children[:-1]] + [end]
            for i, child in enumerate(children):
                self.compile(child, places[i], places[i+1], f"{path}.{i}", scope)
        elif op == "xor":
            for i, child in enumerate(children):
                self.compile(child, start, end, f"{path}.{i}", (*scope, f"{path}/choice:{i}"))
        elif op == "parallel":
            inputs, outputs = [self.place() for _ in children], [self.place() for _ in children]
            self.add(path + ":split", None, [start], inputs, scope)
            self.add(path + ":join", None, outputs, [end], scope)
            for i, child in enumerate(children):
                self.compile(child, inputs[i], outputs[i], f"{path}.{i}", (*scope, f"{path}/parallel:{i}"))
        elif op == "loop":
            # Match the TO_PETRI_NET variant used by the process tree compiler, including
            # single-child loops left after cleanse_tree removes silent nodes.
            # With >=2 children, every child after the body is a redo option;
            # the last child is not an exit activity in that legacy variant.
            entry, after, redo = self.place(), self.place(), self.place()
            self.add(path + ":enter", None, [start], [entry], scope)
            self.compile(children[0], entry, after, path + ".0", (*scope, path + "/loop:body"))
            if len(children) == 1:
                self.add(path + ":redo", None, [after], [entry], scope)
            else:
                self.add(path + ":redo", None, [after], [redo], scope)
                for index, child in enumerate(children[1:], 1):
                    branch_scope = (*scope, path + "/loop:redo")
                    if len(children) > 2:
                        branch_scope = (*branch_scope, f"{path}/redo_choice:{index}")
                    self.compile(child, redo, entry, f"{path}.{index}", branch_scope)
            self.add(path + ":exit", None, [after], [end], scope)
        else:
            raise ValueError(f"Unsupported execution-tree operator: {op}")

    def enabled(self, marking):
        return [t for t in self.transitions if all(marking[p] > 0 for p in t.inputs)]

    @staticmethod
    def fire(marking, transition):
        result = list(marking)
        for p in transition.inputs:
            result[p] -= 1
        for p in transition.outputs:
            result[p] += 1
        return tuple(result)

"""Model-local semantic facts from explicit BPMN metadata, never inferred rules.

This lightweight ontology keeps Activity, Lane, Participant, BusinessObject,
Documentation and Annotation distinct. It does not interpret prose as a hard
precondition, infer synonyms from names, or resolve an external glossary.
"""
from collections import defaultdict
from html import unescape
from html.parser import HTMLParser
import json
import re
import xml.etree.ElementTree as ET

from .config import fingerprint

SCHEMA = "model_local_semantics_v1"
RELATIONS = {
    "in_lane": "Lane",
    "in_participant": "Participant",
    "associated_object": "BusinessObject",
    "has_documentation": "Documentation",
    "has_annotation": "Annotation",
    "glossary_reference": "GlossaryReference",
}
GLOSSARY_KEYS = {"name_glossary", "name_glossary_ref", "nameglossary", "glossaryref", "glossaryreference"}


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def clean_text(value):
    if not isinstance(value, str):
        return ""
    parser = _Text()
    parser.feed(value)
    return " ".join(unescape(" ".join(parser.parts)).split())


def _glossary(value):
    # Preserve reference identity; an unresolved URL is not a definition.
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return sorted(set(re.findall(r"(?:https?://[^\s\"'<>]+)?/glossary/[A-Za-z0-9_-]+", text)))


def _json_model(payload):
    nodes, contexts = {}, {}

    def visit(node, ancestors):
        key = node.get("resourceId")
        kind = node.get("stencil", {}).get("id", "")
        if key:
            if key in nodes:
                raise ValueError("Duplicate raw BPMN node ID")
            props = node.get("properties", {})
            nodes[key] = dict(kind=kind, label=clean_text(props.get("name", "")),
                documentation=clean_text(props.get("documentation", "")),
                annotation=clean_text(props.get("text", "")),
                glossary=sorted({ref for name, value in props.items() if name.lower() in GLOSSARY_KEYS for ref in _glossary(value)}),
                outgoing=[value["resourceId"] for value in node.get("outgoing", []) if value.get("resourceId")],
                source=(node.get("source") or {}).get("resourceId"), target=(node.get("target") or {}).get("resourceId"))
            contexts[key] = list(ancestors)
        next_ancestors = (*ancestors, key) if key and kind in {"Lane", "Pool"} else ancestors
        for child in node.get("childShapes", []):
            visit(child, next_ancestors)

    visit(payload, ())
    links = []
    incoming = defaultdict(list)
    for key, node in nodes.items():
        for target in node["outgoing"]:
            incoming[target].append(key)
    for key, node in nodes.items():
        if node["kind"].startswith("Association"):
            left = [node["source"]] if node["source"] else incoming[key]
            right = [node["target"]] if node["target"] else node["outgoing"]
            links.extend((source, target, key) for source in left for target in right if source in nodes and target in nodes)
    return nodes, contexts, links


def _xml_model(payload):
    root = ET.fromstring(payload)
    nodes, contexts, links = {}, defaultdict(list), []
    elements = {}
    processes = {}

    def tag(node):
        return node.tag.rsplit("}", 1)[-1]

    for element in root.iter():
        key = element.get("id")
        if not key:
            continue
        if key in nodes:
            raise ValueError("Duplicate raw BPMN node ID")
        props = {child.get("metaKey", "").lower(): child.get("metaValue", "")
                 for extension in element if tag(extension) == "extensionElements"
                 for child in extension.iter() if child.get("metaKey")}
        nodes[key] = dict(kind=tag(element), label=clean_text(element.get("name", "")),
            documentation=clean_text(" ".join("".join(child.itertext()) for child in element if tag(child) == "documentation")),
            annotation=clean_text(" ".join("".join(child.itertext()) for child in element if tag(child) == "text")),
            glossary=sorted({ref for name, value in props.items() if name in GLOSSARY_KEYS for ref in _glossary(value)}))
        elements[key] = element
        if tag(element) == "process":
            processes[key] = [child.get("id") for child in element.iter() if child.get("id")]
    for key, element in elements.items():
        kind = tag(element)
        if kind == "lane":
            for child in element:
                if tag(child) == "flowNodeRef" and child.text and child.text.strip() in nodes:
                    contexts[child.text.strip()].append(key)
        elif kind == "participant":
            for target in processes.get(element.get("processRef"), []):
                contexts[target].append(key)
        elif kind == "association":
            if element.get("sourceRef") in nodes and element.get("targetRef") in nodes:
                links.append((element.get("sourceRef"), element.get("targetRef"), key))
        # Input/output associations explicitly name connected data elements. We
        # retain only association, not object state or inferred business order.
        for child in element:
            if tag(child) in {"dataInputAssociation", "dataOutputAssociation"}:
                for reference in child:
                    if tag(reference) in {"sourceRef", "targetRef"} and reference.text:
                        target = reference.text.strip()
                        if target in nodes and target != key:
                            links.append((key, target, child.get("id", key)))
    for key, element in elements.items():
        if tag(element) in {"dataObjectReference", "dataStoreReference"} and not nodes[key]["label"]:
            target = element.get("dataObjectRef") or element.get("dataStoreRef")
            nodes[key]["label"] = nodes.get(target, {}).get("label", "")
    return nodes, contexts, links


class ModelOntology:
    """Facts are local to a source-content hash, not a learned shared ontology."""
    def __init__(self, model):
        payload = json.loads(model["payload"])
        self.source = model["source"]
        self.raw_hash = model["raw_hash"]
        self.nodes, contexts, links = _xml_model(payload) if model["source"] == "FBPM" else _json_model(payload)
        self.facts = defaultdict(list)

        def add(subject, relation, target, value, source_element):
            if not value:
                return
            fact = dict(id="F:"+fingerprint([self.raw_hash, subject, relation, target, value, source_element])[:20],
                subject=subject, relation=relation, object_type=RELATIONS[relation], object_id=target,
                value=value, source_element=source_element)
            if fact not in self.facts[subject]:
                self.facts[subject].append(fact)

        for key, node in self.nodes.items():
            for parent in contexts.get(key, []):
                kind = self.nodes[parent]["kind"].lower()
                if kind == "lane":
                    add(key, "in_lane", parent, self.nodes[parent]["label"], parent)
                elif kind in {"pool", "participant"}:
                    add(key, "in_participant", parent, self.nodes[parent]["label"], parent)
            add(key, "has_documentation", key, node["documentation"], key)
            for ref in node["glossary"]:
                add(key, "glossary_reference", ref, ref, key)
        objects = {"dataobject", "dataobjectreference", "datastore", "datastorereference"}
        for source, target, edge in links:
            for subject, other in ((source, target), (target, source)):
                kind = self.nodes[other]["kind"].lower()
                if kind in objects:
                    add(subject, "associated_object", other, self.nodes[other]["label"], edge)
                elif kind == "textannotation":
                    add(subject, "has_annotation", other, self.nodes[other]["annotation"], edge)
        for facts in self.facts.values():
            facts.sort(key=lambda fact: (fact["relation"], fact["object_id"], fact["value"]))

    def evidence(self, activities, raw_candidates, mapping, alignment=None):
        positions = defaultdict(set)
        bases = defaultdict(set)
        deviations, nearby = set(), set()
        for index, candidates in enumerate(mapping, 1):
            for candidate in candidates:
                positions[candidate["node_id"]].add(index)
                bases[candidate["node_id"]].add(candidate["basis"])
        # Also explain possible missing activities, without treating that
        # alignment hypothesis as proof that its metadata caused the anomaly.
        for path in (alignment or {}).get("paths", []):
            for move in path["moves"]:
                if move["kind"] == "model":
                    positions.setdefault(move["node_id"], set())
                    deviations.add(move["node_id"])
                for index in range(max(1, move["position"]-1), min(len(mapping), move["position"]+1)+1):
                    nearby.update(value["node_id"] for value in mapping[index-1])
        labels = {activity["id"]: activity["label"] for activity in activities}
        result = []
        for node_id in sorted(positions, key=lambda key: (0 if key in deviations else 1 if key in nearby else 2,
                                                         min(positions[key], default=len(mapping)+1), key)):
            raw_ids = raw_candidates.get(node_id, [])
            values = [dict(fact) for raw_id in raw_ids for fact in self.facts.get(raw_id, [])]
            if not values:
                continue
            # Bound the prompt view, retaining full values in the audit artifact.
            view = [dict(relation=fact["relation"], value=fact["value"][:240]) for fact in values[:4]]
            reliable = len(raw_ids) == 1 and bases[node_id] == {"exact"}
            result.append(dict(kind="model_semantics", status="support" if reliable else "hypothesis",
                positions=sorted(positions[node_id]), node_ids=[node_id],
                scope=dict(kind="model_local_activity", raw_node_candidates=raw_ids),
                reliability="explicit_model_metadata" if reliable else "conditional",
                schema=SCHEMA, facts=values, facts_omitted_from_view=max(0, len(values)-len(view)),
                description=f"{'Model-local' if reliable else 'Candidate model-local'} semantic context for activity {labels[node_id]!r}: " + json.dumps(view, ensure_ascii=False, separators=(",", ":")),
                provenance=dict(source=self.source, raw_hash=self.raw_hash)))
        return result

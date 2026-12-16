"""Select the old evidence implementation or BDE-OP explicitly, by configuration."""
import json
from pathlib import Path


def load_backend(config_path=None):
    if config_path is None:
        import qwen_evidence as backend
        return None, backend
    document = json.loads(Path(config_path).read_text(encoding="utf-8"))
    method = document.get("method")
    if method == "bde_op_v1":
        from .config import BdeOpConfig
        from . import qwen as backend
        return BdeOpConfig(**document), backend
    if method is not None:
        raise ValueError(f"Unknown evidence method: {method}")
    from process_evidence.config import EvidenceConfig
    import qwen_evidence as backend
    return EvidenceConfig(**document), backend


def load_ontology(config, path=None):
    if getattr(config, "method", None) == "bde_op_v1":
        from .knowledge import Knowledge
        if not path or path == "configs/evidence/ontology.json":
            raise ValueError("BDE-OP requires explicit D1/D2 --ontology configs/bde_op/knowledge_D*.json")
        return Knowledge.load(path)
    from process_evidence.ontology import Ontology
    return Ontology.load(path) if config.ontology else Ontology()

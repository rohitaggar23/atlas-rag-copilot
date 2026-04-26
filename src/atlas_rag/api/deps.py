from __future__ import annotations

import os

from atlas_rag.container import ServiceContainer, build_container


def get_container() -> ServiceContainer:
    config_path = os.getenv("ATLAS_RAG_CONFIG")
    return build_container(config_path)

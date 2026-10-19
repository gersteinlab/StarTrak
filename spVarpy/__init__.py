"""phyloembed: multimodal phylogenetic embedding for spatial transcriptomics."""

def __getattr__(name: str):
    if name == "PhyloEmbedder":
        from .api import PhyloEmbedder

        return PhyloEmbedder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

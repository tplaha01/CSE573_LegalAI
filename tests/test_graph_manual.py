import sys
import unittest
from pathlib import Path


sys.path.insert(
    0,
    str(Path("src").resolve())
)


from agentic_law_data.graph import Graph


GRAPH_PATH = Path("data/processed/graph")


@unittest.skipUnless((GRAPH_PATH / "graph.json").exists(), "processed citation graph is not available")
class ManualGraphProbe(unittest.TestCase):
    def test_print_neighbors(self):
        graph = Graph.from_directory(GRAPH_PATH)
        seed_ids = ["1780900"]
        neighbors = graph.expand(
            seed_ids,
            direction="outgoing",
            hops=1,
            require_text=False,
            case_only=True,
            exclude_ids=[],
        )
        print("Seed cases:", seed_ids)
        print("Graph neighbors:")
        for neighbor in neighbors:
            print(neighbor)

import re
import unittest
from pathlib import Path


class Documentation(unittest.TestCase):
    def test_relative_paths(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual({p.stem for p in root.glob("*.md")},
                         {"AGENTS", "PLAN", "PROGRESS", "README"})
        for pattern in ("*.md", "docs/**/*.md", "results/**/*.md"):
            for doc in root.glob(pattern):
                for ref in re.findall(r"\]\(([^)#]+)", doc.read_text()):
                    if "://" not in ref:
                        self.assertTrue((doc.parent / ref).exists(), (doc, ref))

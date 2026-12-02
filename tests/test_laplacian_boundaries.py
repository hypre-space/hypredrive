"""Check the prescribed faces and the single free node of a 3x3x3 mesh."""

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def main():
    # For a unit value on y=0 the center is the sum of the weights on that
    # face divided by the sum over all in-domain neighbors.
    for stencil, center in [(7, 1 / 6), (19, 3 / 12), (27, 9 / 26), (125, 1.08 / 6.2)]:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as work:
            subprocess.run([*sys.argv[1:], "-n", "3", "3", "3", "-P", "2", "1", "1",
                            "-s", str(stencil), "-ns", "1", "-vis", "1", "-v", "0"],
                           cwd=work, check=True)
            seen = set()
            for path in Path(work).glob("*.vtr"):
                piece = ET.parse(path).find(".//Piece")
                x0, x1, y0, y1, z0, z1 = map(int, piece.get("Extent").split())
                coords = [(x, y, z) for z in range(z0, z1 + 1) for y in range(y0, y1 + 1)
                          for x in range(x0, x1 + 1)]
                values = piece.find(".//DataArray[@Name='solution']").text.split()
                assert len(coords) == len(values)
                for point, value in zip(coords, values):
                    expected = center if point == (1, 1, 1) else float(point[1] == 0)
                    assert math.isclose(float(value), expected, abs_tol=1e-6), (
                        stencil, point, value, expected)
                seen.update(coords)
            assert len(seen) == 27


if __name__ == "__main__":
    main()

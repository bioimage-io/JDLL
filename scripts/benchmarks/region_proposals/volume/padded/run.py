"""Compile and repeat all paired 3D experiments with bounded memory."""
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
METHODS = ["E-greedy","H-swap","C-swap","F-greedy","D-swap","A-greedy","K-greedy","B-greedy",
           "C-greedy","E-swap","A-swap","D-greedy","K-swap","H-greedy","B-swap"]


def main():
    jdk = Path(os.environ["JAVA_HOME"]) / "bin"
    with tempfile.TemporaryDirectory(prefix="jdll-core-coverage-") as work:
        temp = Path(work)
        sources = [ROOT.parent.parent/"ProposalBenchmark.java", ROOT.parent/"VolumeBenchmark.java",
                   ROOT/"PaddedBenchmark.java"]
        subprocess.run([jdk/"javac", "-encoding", "UTF-8", "-d", temp, *sources], check=True)
        for half in ("false","true"):
            for name in METHODS:
                method, selector = name.split("-")
                subprocess.run([jdk/"java", "-Xms32m", "-Xmx256m", "-XX:+UseSerialGC",
                                "-Djdll.halfDiameter="+half, "-cp", temp, "PaddedBenchmark",
                                method, selector, temp], check=True)
        from coverage_report import summarize
        summarize(temp, ROOT)


if __name__ == "__main__":
    main()

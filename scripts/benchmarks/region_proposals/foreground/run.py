"""Reproduce the foreground benchmark and remove raw samples after aggregation."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    raw = Path(tempfile.mkdtemp(prefix="jdll-foreground-"))
    print(f"Raw samples and classes: {raw}", flush=True)
    home = os.environ.get("JAVA_HOME")
    jdk = Path(home, "bin") if home else None
    javac = str(jdk / "javac") if jdk else "javac"
    java = str(jdk / "java") if jdk else "java"
    sources = [ROOT / "ProposalBenchmark.java", ROOT / "volume/VolumeBenchmark.java",
               ROOT / "volume/padded/PaddedBenchmark.java", HERE / "ForegroundBenchmark.java"]
    subprocess.run([javac, "-encoding", "UTF-8", "-d", str(raw), *map(str, sources)], check=True)
    subprocess.run([java, "-Xmx384m", "-cp", str(raw), "ForegroundBenchmark", "--check"], check=True)
    for profile in ("uniform", "16", "32"):
        for dim in ("2", "3"):
            subprocess.run([java, "-Xms48m", "-Xmx384m", "-XX:+UseSerialGC", "-cp", str(raw),
                            "ForegroundBenchmark", dim, profile, str(raw)], check=True)
    subprocess.run([java, "-Xms48m", "-Xmx384m", "-XX:+UseSerialGC", "-cp", str(raw),
                    "ForegroundBenchmark", "--audit", str(HERE / "whole_cells.csv")], check=True)
    from foreground_report import summarize
    summarize(raw, HERE)
    shutil.rmtree(raw)


if __name__ == "__main__":
    main()

"""Single script that regenerates every result, table, figure and the report of the study (committed outcome 1).
Each step is resumable: finished work is detected and skipped.

  python run_all.py                 # everything (about 5 GPU-hours on one 16 GB GPU)
  python run_all.py --from analysis # only re-analyse existing raw results

Steps: data -> tests -> manifest -> calibrate -> validate -> clean -> degrade -> enhance -> analysis (+ diagnostics) -> figures ->
visuals -> [Part II] assess -> frontend -> frontend_analysis -> report.
GPU steps use CUDA_VISIBLE_DEVICES from the environment."""
import argparse, os, subprocess, sys
from prc import config as C

STEPS = ["data", "tests", "manifest", "calibrate", "validate", "clean", "degrade", "enhance", "analysis", "figures",
         "visuals", "assess", "frontend", "frontend_analysis", "report"]


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=C.ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="data", choices=STEPS)
    ap.add_argument("--only", default=None, choices=STEPS)
    a = ap.parse_args()
    todo = [a.only] if a.only else STEPS[STEPS.index(a.start):]
    py = sys.executable
    for step in todo:
        print(f"===== {step} =====", flush=True)
        if step == "data":
            missing = [s for s in C.SEQUENCES if not os.path.exists(f"{C.TGZ}/{s}.tgz")]
            if missing:
                sys.exit(f"download these TUM RGB-D archives into {C.TGZ}: {missing} "
                         "(https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)")
            from prc import tum
            for s in C.SEQUENCES:
                print(s, len(tum.frames(s)), "frames")
        elif step == "tests":
            sh(py, "-m", "tests.test_classical_ops")
        elif step == "manifest":
            if not os.path.exists(C.MANIFEST):
                from prc import manifest
                manifest.build()
            print("manifest:", C.MANIFEST)
        elif step == "calibrate":
            if not os.path.exists(f"{C.RESULTS}/conf_thresholds.json"):
                sh(py, "-m", "prc.calibrate")
        elif step == "validate":
            sh(py, "-m", "prc.validate")
        elif step in ("clean", "degrade", "enhance"):
            sh(py, "-m", "prc.runner", "--stage", step)
        elif step == "analysis":
            sh(py, "-m", "prc.analysis")
            sh(py, "-m", "prc.diagnostics")              # post-hoc failure diagnostics (labelled as such in the report)
        elif step == "figures":
            sh(py, "-m", "prc.figures")
        elif step == "visuals":
            sh(py, "-m", "prc.visuals")
        elif step == "assess":                           # Part II: no-reference degradation detector + blind PSF (CPU)
            sh(py, "-m", "prc.nriqa")
        elif step == "frontend":                         # Part II: restoration bank x 3 models (GPU), then blind-PSF Wiener
            sh(py, "-m", "prc.frontend")
            sh(py, "-m", "prc.frontend", "--extra", "motion_blur:wiener_est")
        elif step == "frontend_analysis":
            sh(py, "-m", "prc.frontend_analysis")
            sh(py, "-m", "prc.frontend_figs")            # restoration examples (CPU)
            sh(py, "-m", "prc.frontend_figs", "scan")    # virtual laser scan (GPU)
        elif step == "report":
            sh("bash", "report/build.sh")


if __name__ == "__main__":
    main()

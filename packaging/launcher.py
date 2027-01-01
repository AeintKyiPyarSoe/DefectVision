"""Start of both Windows programs: DefectVision.exe opens the window, defectvision-cli.exe checks folders."""
import multiprocessing
import sys
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if Path(sys.executable).stem.lower().endswith("-cli"):
        from defectvision.cli import main
    else:
        from defectvision.desktop import main
    main()

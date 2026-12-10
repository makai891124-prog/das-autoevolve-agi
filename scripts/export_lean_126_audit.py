"""Runs `lake env lean AuditAll.lean` on `DASFoundations` (Modules 1-8) and exports exact 126-theorem JSON audit."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
LEAN_DIR = WORKSPACE_ROOT / "das-distinction-foundations" / "lean"
LAKE_EXE = WORKSPACE_ROOT / "tools" / "lean-4.35.0-rc3-windows" / "bin" / "lake.exe"
OUT_JSON = Path(__file__).resolve().parent.parent / "results" / "lean_126_audit_summary.json"


def main() -> None:
    env = os.environ.copy()
    if LAKE_EXE.exists():
        env["PATH"] = f"{LAKE_EXE.parent};{env.get('PATH', '')}"
        lake_cmd = str(LAKE_EXE)
    else:
        lake_cmd = "lake"

    proc = subprocess.run(
        [lake_cmd, "env", "lean", "AuditAll.lean"],
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    text = proc.stdout + "\n" + proc.stderr
    zero_ax, constructive_no_choice, std_three, custom_bad = [], [], [], []

    for m in re.finditer(r"'([^']+)'\s+(does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])", text):
        thm = m.group(1)
        if m.group(2).startswith("does not"):
            zero_ax.append(thm)
        else:
            axs = [a.strip() for a in m.group(3).split(",") if a.strip()]
            if any(a not in ("propext", "Quot.sound", "Classical.choice") for a in axs):
                custom_bad.append({"theorem": thm, "axioms": axs})
            elif "Classical.choice" not in axs:
                constructive_no_choice.append(thm)
            else:
                std_three.append(thm)

    total = len(zero_ax) + len(constructive_no_choice) + len(std_three) + len(custom_bad)
    mod8 = [t for t in (zero_ax + constructive_no_choice + std_three) if "GodelEvolutionAndContinualAGI" in t]
    report = {
        "foundation": "DASFoundations (Zero-Import Lean 4.35, Modules 1-8)",
        "total_audited_theorems": total,
        "zero_axiom_count": len(zero_ax),
        "constructive_no_choice_count": len(constructive_no_choice),
        "standard_three_axiom_count": len(std_three),
        "bad_or_custom_axiom_count": len(custom_bad),
        "module8_godel_evolution_theorem_count": len(mod8),
        "module8_theorems": mod8,
        "status": "PASS" if (total >= 126 and len(custom_bad) == 0) else "FAIL",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "module8_theorems"}, indent=2))


if __name__ == "__main__":
    main()

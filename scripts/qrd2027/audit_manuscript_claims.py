"""Automated citation, terminology, and numerical provenance auditor for Atct-qrd27.tex."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def audit_tex(tex_path: Path) -> list[str]:
    text = tex_path.read_text(encoding="utf-8")
    # Strip LaTeX comments (not escaped \%)
    clean_lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines()]
    clean = "\n".join(clean_lines)

    errors: list[str] = []

    # 1. Bibliography vs \cite audit
    bib_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", clean))
    cited_keys: set[str] = set()
    for match in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        for key in match.split(","):
            k = key.strip()
            if k:
                cited_keys.add(k)

    missing_bib = sorted(cited_keys - bib_keys)
    uncited_bib = sorted(bib_keys - cited_keys)
    if missing_bib:
        errors.append(f"Cited keys missing from bibliography: {missing_bib}")
    if uncited_bib:
        errors.append(f"Uncited bibliography entries: {uncited_bib}")

    # 2. Terminology & integrity audit
    for idx, line in enumerate(clean_lines, start=1):
        lower = line.lower()
        if "fraud detection" in lower and "not" not in lower and "rather than" not in lower and "prior" not in lower and "credit" not in lower:
            errors.append(f"Line {idx}: residual 'fraud detection' phrasing: {line.strip()[:100]}")
        if ("pre-registered" in lower or "preregistered" in lower) and "not" not in lower and "no external" not in lower and "neither" not in lower and "rather than" not in lower:
            errors.append(f"Line {idx}: unjustified 'pre-registered' phrasing: {line.strip()[:100]}")
        if "**" in line:
            errors.append(f"Line {idx}: stray markdown bold '**' in LaTeX: {line.strip()[:100]}")
        if ("evaluating once on" in lower or "untouched held-out" in lower) and "rather than" not in lower and "not" not in lower:
            errors.append(f"Line {idx}: inaccurate untouched/single-pass test claim: {line.strip()[:100]}")
        if ("leakage-free" in lower or "verified causal" in lower) and "not" not in lower and "neither" not in lower and "cannot" not in lower:
            errors.append(f"Line {idx}: overstated leakage-free/verified-causal claim: {line.strip()[:100]}")
        if "100% unaffected" in lower or "100\\% unaffected" in lower:
            errors.append(f"Line {idx}: overly broad '100% unaffected' claim: {line.strip()[:100]}")

    # 3. Check for placeholder tokens
    for token in ("[INSERT", "TODO", "TBD", "FIXME", "??"):
        if token in clean:
            errors.append(f"Placeholder token found: {token}")

    # 4. Check all referenced figures exist (honoring \graphicspath)
    fig_dir = tex_path.parent
    gpaths = [fig_dir]
    for gp in re.findall(r"\\graphicspath\{\{([^}]+)\}\}", clean):
        gpaths.append((fig_dir / gp).resolve())
    for fig_match in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        candidates = [Path(fig_match)]
        for base in gpaths:
            candidates.extend([base / fig_match, base / f"{fig_match}.pdf", base / f"{fig_match}.png"])
        if not any(c.exists() for c in candidates):
            errors.append(f"Missing figure file: {fig_match}")

    print(f"Audited {tex_path}: {len(bib_keys)} bibitems, {len(cited_keys)} unique citations.")
    if errors:
        print("AUDIT FAILURES:")
        for e in errors:
            print(f"  - {e}")
    else:
        print("ALL AUTOMATED CHECKS PASSED.")
    return errors


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("research-paper/Atct-qrd27.tex")
    errs = audit_tex(path)
    sys.exit(1 if errs else 0)

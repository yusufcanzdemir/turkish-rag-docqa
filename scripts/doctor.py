"""Check the setup: Python, packages, device, Ollama, PDFs, chunks, index and models.

Prints one line per check with the command that fixes a problem; exit code 1 if any check
fails. The web UI shows the same checks in its system status panel (/api/diagnostics).

Usage:
    python scripts/doctor.py [--config configs/final_struct_rerank.yaml]
"""

import argparse
import sys

from rag_assistant.diagnostics import FAIL, overall_status, run_checks
from rag_assistant.pipeline import DEFAULT_CONFIG

SYMBOLS = {"ok": "[ OK ]", "warn": "[UYARI]", "fail": "[HATA]"}


def main() -> int:
    """Run the checks and print them; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    checks = run_checks(args.config)
    for check in checks:
        # Plain output on stdout: this script reports to the user, it is not a log.
        sys.stdout.write(f"{SYMBOLS[check.status]} {check.title}: {check.detail}\n")
        if check.fix and check.status != "ok":
            sys.stdout.write(f"        -> {check.fix}\n")
    status = overall_status(checks)
    # The UI reads its config from RAG_CONFIG; only a non-default config needs it.
    env = "" if args.config == DEFAULT_CONFIG else f"RAG_CONFIG={args.config} "
    summary = {
        "ok": f"Her şey hazır: {env}uvicorn app.api:app ile arayüzü başlatın.",
        "warn": "Sistem çalışır; uyarılara bakın.",
        "fail": "Eksikler var: yukarıdaki komutları sırayla çalıştırın.",
    }[status]
    sys.stdout.write(f"\n{summary}\n")
    return 1 if status == FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

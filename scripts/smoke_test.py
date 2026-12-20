"""Check a running server against the examples of the user guide (Kullanım Kılavuzu).

Asks the guide's example questions through the HTTP API and compares the answers with the
expected output: a cited answer from the ALES guide (page 26) and a refusal for a question the
documents do not cover. Needs only the standard library, so it works the same on Linux, macOS
and Windows while the web UI is running (no second copy of the models on the GPU).

Usage:
    uvicorn app.api:app                 # in another terminal
    python scripts/smoke_test.py [--url http://127.0.0.1:8000]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

REFUSAL = "Bu bilgi dokümanlarda yer almıyor."


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def _ask(url: str, question: str) -> tuple[dict, float]:
    body = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(f"{url}/api/ask", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response), time.perf_counter() - start


def _wait_ready(url: str, timeout: float) -> dict:
    """Wait until /api/health reports ok (the models load after the server starts)."""
    deadline = time.monotonic() + timeout
    health: dict = {}
    while time.monotonic() < deadline:
        try:
            health = _get(f"{url}/api/health")
            if health.get("status") == "ok":
                return health
        except (urllib.error.URLError, OSError):
            pass  # server still starting
        time.sleep(3)
    return health


def _report(ok: bool, title: str, detail: str) -> bool:
    # Plain output on stdout: this script reports to the user, it is not a log.
    sys.stdout.write(f"{'[ OK ]' if ok else '[HATA]'} {title}: {detail}\n")
    return ok


def main() -> int:
    """Run the guide's examples against the server; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait", type=float, default=300, help="seconds to wait for the server")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    health = _wait_ready(url, args.wait)
    if not _report(health.get("status") == "ok", "Sunucu", json.dumps(health, ensure_ascii=False)):
        sys.stdout.write("\nSunucu hazır değil: uvicorn app.api:app çalışıyor mu? doctor.py?\n")
        return 1

    results = []
    # Kılavuz, Örnek 1: cited answer.
    data, seconds = _ask(url, "ALES sonuçlarını nereden öğrenebilirim?")
    first = data["sources"][0] if data["sources"] else {}
    results.append(_report(not data["abstained"], "Örnek 1 cevaplandı", f"{seconds:.1f} sn"))
    results.append(
        _report(
            first.get("source") == "basvuru-kilavuzu-pijez5-06105839.pdf"
            and first.get("page") == 26,
            "Örnek 1 kaynağı",
            f"[1] {first.get('title')}, s.{first.get('page')}",
        )
    )
    results.append(
        _report(
            "sonuc.osym.gov.tr" in data["answer"],
            "Örnek 1 cevabı",
            data["answer"][:160].replace("\n", " ") + "…",
        )
    )
    # Kılavuz, Örnek 5: refusal (layer 1, no LLM call).
    data, seconds = _ask(url, "Futbolda ofsayt kuralı nedir?")
    results.append(
        _report(
            data["abstained"] and data["answer"].strip() == REFUSAL,
            "Örnek 5 reddedildi",
            f"{data['answer'].strip()} ({data.get('abstain_reason')}, {seconds:.1f} sn)",
        )
    )

    ok = all(results)
    sys.stdout.write(
        "\nKılavuzdaki örnekler doğrulandı.\n" if ok else "\nBeklenen çıktıdan farklılık var.\n"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

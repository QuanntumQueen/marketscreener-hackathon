"""Build the portable demo from synthetic candles only."""
import json
from pathlib import Path


def generate_sample():
    from dashboard import STEPS, payload

    sample = {}
    for tf in STEPS:
        result = payload("demo", "DEMO", tf, None)
        assert result["symbols"] == ["DEMO"] and result["bars"]
        sample[tf] = dict(result, src="demo", record=False, archive=False)
    return sample


def build(reuse=False):
    root = Path(__file__).resolve().parent
    if reuse:
        old = (root / "MarketScreener.html").read_text(encoding="utf-8-sig")
        marker = '<script id="sample" type="application/json">'
        sample = json.loads(old.split(marker, 1)[1].split("</script>", 1)[0])
    else:
        sample = generate_sample()
    data = json.dumps(sample, separators=(",", ":"), allow_nan=False)
    assert "<" not in data
    template = (root / "dashboard.html").read_text(encoding="utf-8-sig")
    script = (root / "dashboard.js").read_text(encoding="utf-8-sig")
    marker = '<script src="/dashboard.js"></script>'
    assert template.count(marker) == 1
    page = template.replace(
        marker,
        '<script id="sample" type="application/json">' + data +
        '</script><script>' + script + '</script>',
    )
    page = page.replace("<title>", """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:"><title>""")
    (root / "MarketScreener.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true",
                        help="Use embedded DEMO predictions without models or dependencies")
    build(parser.parse_args().reuse)

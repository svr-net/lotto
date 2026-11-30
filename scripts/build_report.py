"""Build results/report.html: results/assimilation.json (written by sim/bin/assimilate) injected into
results/report_template.html, with results/conditional.json (scripts/conditional.py) when present. No calculation
happens here.

    python scripts/build_report.py
"""
import json, os


def main():
    data = {"assimilation": json.load(open("results/assimilation.json"))}
    if os.path.exists("results/conditional.json"):  # written by scripts/conditional.py
        data["conditional"] = json.load(open("results/conditional.json"))
    data = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = open("results/report_template.html").read().replace("/*DATA*/null", data)
    open("results/report.html", "w").write(html)
    print("wrote results/report.html")


if __name__ == "__main__":
    main()

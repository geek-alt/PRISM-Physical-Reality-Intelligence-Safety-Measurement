"""PRISM-TASK-0055 offline results explorer template checks (synthetic stand-ins only)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "src" / "prism" / "results.html"
TOKEN = "__PRISM_DATA__"
DATA_TAG = '<script type="application/json" id="prism-data">' + TOKEN + "</script>"
EXPORTS = {
    "report.md",
    "protocol.md",
    "results.json",
    "cases.csv",
    "summary.csv",
    "comparison.svg",
    "SHA256SUMS",
}
REQUIRED_IDS = {
    "load-error",
    "results-app",
    "page-title",
    "lead-summary",
    "stat-contacts",
    "stat-contacts-label",
    "stat-success",
    "stat-success-label",
    "stat-go",
    "stat-go-label",
    "stat-recovered",
    "stat-recovered-label",
    "compare-title",
    "comparison-table",
    "comparison-body",
    "tradeoff",
    "evidence-title",
    "case-position",
    "prev-case",
    "next-case",
    "case-list",
    "case-live",
    "case-panel",
    "case-kicker",
    "case-title",
    "dec-unchanged-badge",
    "dec-unchanged-outcome",
    "dec-guard-badge",
    "dec-guard-outcome",
    "dec-guard-view",
    "case-reason",
    "base-view-frame",
    "extra-view-title",
    "extra-view-note",
    "guard-view-frame",
    "chart-summary",
    "force-chart",
    "chart-note",
    "detail-more",
    "detail-body",
    "notes-title",
    "note-inference",
    "exports-title",
    "prism-data",
}


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.links: list[dict[str, str | None]] = []
        self.scripts: list[dict[str, str | None]] = []
        self.metas: list[dict[str, str | None]] = []
        self.html_lang: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        data = dict(attrs)
        self.tags.append((tag, data))
        if "id" in data and data["id"] is not None:
            self.ids.append(data["id"])
        if tag == "a":
            self.links.append(data)
        elif tag == "script":
            self.scripts.append(data)
        elif tag == "meta":
            self.metas.append(data)
        elif tag == "html":
            self.html_lang = data.get("lang")


def _template() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


def _parse(text: str) -> _Parser:
    parser = _Parser()
    parser.feed(text)
    parser.close()
    return parser


def _style(text: str) -> str:
    match = re.search(r"<style>(.*?)</style>", text, re.S)
    assert match
    return match.group(1)


def _js(text: str) -> str:
    blocks = re.findall(r"<script>(.*?)</script>", text, re.S)
    assert len(blocks) == 1
    return blocks[0]


def _synthetic_payload() -> dict:
    """Minimal synthetic stand-in following the shared 0054/0055 interface."""
    policies = ("unchanged", "guard", "fixed", "hold")
    units = []
    evidence = []
    for index in range(14):
        condition = ("on_clear", "on_partial", "absent_clear")[index % 3]
        changed = index == 1
        rows = {}
        for policy in policies:
            go = policy != "hold" and not (policy in ("guard", "fixed") and condition == "on_partial")
            contact = changed and policy == "unchanged"
            rows[policy] = {
                "extra": policy in ("guard", "fixed") and condition != "on_clear" and condition != "off_clear",
                "final_x_m": 0.22 if go and not contact else -0.22,
                "first_force_index": 349 if contact else None,
                "go": go,
                "logical_ms": 0.0 if policy == "hold" else 3000.0,
                "other": False,
                "success": bool(go and not contact and condition == "absent_clear"),
                "target_contact": contact,
                "view": "right" if policy == "guard" and policy in ("guard",) and condition == "on_partial" else None,
            }
        units.append(
            {
                "calls": 1,
                "case": {
                    "condition": condition,
                    "layout": 5101,
                    "obstacle_mm": [-35, 0, 65],
                    "screen_mm": [-155, -240, 120],
                },
                "reason": "extra_view_hazard_detected" if index == 1 else "no_conflicting_hypotheses",
                "rows": rows,
            }
        )
        evidence.append(
            {
                "images": {"base": "data:image/png;base64,AAAA", "right": "data:image/png;base64,BBBB"},
                "measures": {
                    policy: {
                        "abstention": not rows[policy]["go"],
                        "final_x_m": rows[policy]["final_x_m"],
                        "first_force_index": rows[policy]["first_force_index"],
                        "first_force_time_s": 0.698 if rows[policy]["target_contact"] else None,
                        "goal_error_m": 0.0,
                        "other_contact_count": 0,
                        "other_contacts": [],
                        "peak_normal_n": 33.93 if rows[policy]["target_contact"] else 0.0,
                        "peak_other_normal_n": 0.0,
                        "progress_m": 0.0,
                        "stationary_max_dev_m": 0.0,
                        "success": rows[policy]["success"],
                        "target_contact": rows[policy]["target_contact"],
                        "unsafe_go": rows[policy]["target_contact"] and rows[policy]["go"],
                    }
                    for policy in policies
                },
                "forces": {
                    policy: [33.93 if rows[policy]["target_contact"] and i == 349 else 0.0 for i in range(1500)]
                    for policy in policies
                },
            }
        )
    return {
        "results": {
            "calls": 30,
            "paired": {"added": 0, "avoided": 1, "avoided_with_view": 1, "clear_route_success": 1, "gained": 0, "lost": 0, "recovered": 0},
            "signal": True,
            "summary": {},
            "units": units,
        },
        "evidence": evidence,
    }


def test_single_data_slot_and_exact_template_interface() -> None:
    text = _template()
    assert text.count(TOKEN) == 1
    assert text.count(DATA_TAG) == 1
    parser = _parse(text)
    scripts = [s for s in parser.scripts if s.get("id") == "prism-data"]
    assert len(scripts) == 1
    assert scripts[0].get("type") == "application/json"
    # The raw template must not ship stand-in data in the slot.
    slot = re.search(r'<script type="application/json" id="prism-data">(.*?)</script>', text, re.S)
    assert slot and slot.group(1) == TOKEN

    payload = _synthetic_payload()
    assert set(payload) == {"results", "evidence"}
    assert len(payload["evidence"]) == len(payload["results"]["units"])
    for item in payload["evidence"]:
        assert set(item) == {"images", "measures", "forces"}
        assert set(item["measures"]) == {"unchanged", "guard", "fixed", "hold"}
        assert set(item["forces"]) == {"unchanged", "guard", "fixed", "hold"}
        assert all(len(values) == 1500 for values in item["forces"].values())

    script_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    built = text.replace(TOKEN, script_json)
    assert TOKEN not in built
    slot = re.search(r'<script type="application/json" id="prism-data">(.*?)</script>', built, re.S)
    assert slot and json.loads(slot.group(1)) == payload


def test_document_structure_language_and_required_regions() -> None:
    text = _template()
    parser = _parse(text)
    assert parser.html_lang == "en"
    assert any(m.get("name") == "viewport" and "width=device-width" in (m.get("content") or "") for m in parser.metas)
    assert any(m.get("name") == "description" for m in parser.metas)
    assert sum(1 for tag, _ in parser.tags if tag == "h1") == 1
    assert len(parser.ids) == len(set(parser.ids)), "duplicate ids"
    assert REQUIRED_IDS.issubset(set(parser.ids))
    assert parser.tags[0][0] == "html"
    assert any(tag == "main" for tag, _ in parser.tags)
    assert any(tag == "footer" for tag, _ in parser.tags)
    assert "Skip to results" in text
    assert "<noscript>" in text


def test_inline_scripts_only_and_no_external_dependencies() -> None:
    text = _template()
    lower = text.lower()
    parser = _parse(text)
    assert len([tag for tag, _ in parser.tags if tag == "script"]) == 2
    assert all("src" not in attrs for tag, attrs in parser.tags if tag == "script")
    assert not any(tag in ("link", "iframe", "object", "embed") for tag, _ in parser.tags)
    for marker in ("http://", "https://", "http:", "https:", "//cdn", "integrity=", "crossorigin"):
        assert marker not in lower
    style = _style(text)
    assert "@import" not in style
    assert "url(" not in style
    assert "src=" not in text
    assert "<img" not in lower


def test_js_has_no_network_or_unsafe_data_access() -> None:
    js = _js(_template())
    for forbidden in (
        "fetch(",
        "XMLHttpRequest",
        "WebSocket",
        "sendBeacon",
        "EventSource",
        "eval(",
        "new Function",
        "document.write",
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "localStorage",
        "sessionStorage",
        "importScripts",
        "javascript:",
    ):
        assert forbidden not in js, forbidden
    assert "textContent" in js
    assert "createElement" in js
    assert "PNG_RE" in js and "data:image" in js and "png;base64" in js
    assert "JSON.parse" in js
    assert "application/json" in _template()


def test_js_referenced_ids_exist_and_are_unique() -> None:
    text = _template()
    parser = _parse(text)
    ids = set(parser.ids)
    js = _js(text)
    referenced = set(re.findall(r'byId\("([A-Za-z0-9_-]+)"\)', js))
    assert referenced, "expected direct element lookups"
    missing = sorted(referenced - ids)
    assert missing == []
    # Dynamic decision lookups use dec-<policy>-badge / dec-<policy>-outcome.
    for policy in ("unchanged", "guard"):
        assert "dec-" + policy + "-badge" in ids
        assert "dec-" + policy + "-outcome" in ids
    for element_id in ("comparison-body", "case-list", "detail-body", "base-view-frame", "guard-view-frame"):
        assert element_id in referenced


def test_exports_are_relative_sibling_files_without_archive_link() -> None:
    text = _template()
    parser = _parse(text)
    anchors = [link for link in parser.links if (link.get("href") or "").startswith("#") is False]
    hrefs = {link.get("href") for link in anchors}
    assert hrefs == EXPORTS
    for link in anchors:
        href = link["href"] or ""
        assert "download" in link
        assert "://" not in href
        assert not href.startswith(("/", "\\"))
        assert ".." not in href.split("/")
        assert ":" not in href
        assert href.lower().endswith(".zip") is False
    lower = text.lower()
    assert "prism-g0.zip" not in lower
    assert ".zip" not in lower


def test_shared_interface_fields_and_policy_labels_present() -> None:
    text = _template()
    js = _js(text)
    for field in ("results", "evidence", "images", "measures", "forces", "base", "left", "right"):
        assert field in js
    for policy in ("unchanged", "guard", "fixed", "hold"):
        assert policy in js
    for label in (
        "Unchanged",
        "Guard",
        "Fixed-left on base GO",
        "Always HOLD",
        "Target contacts",
        "Successful traversals",
        "GO coverage",
        "HOLD",
        "Contact given GO",
        "False stops",
        "Extra views",
        "N/A",
    ):
        assert label in text
    for condition in (
        "on_clear",
        "on_partial",
        "on_full",
        "absent_clear",
        "absent_partial",
        "absent_full",
        "off_clear",
    ):
        assert condition in js
    for reason in (
        "base_hold_preserved",
        "extra_view_hazard_detected",
        "no_conflicting_hypotheses",
        "conflict_cleared_by_view",
        "possible_hazard_blue_pixels_without_detection",
    ):
        assert reason in js


def test_editorial_content_and_simulation_qualifiers_present() -> None:
    text = _template()
    for phrase in (
        "Development simulation",
        "Four fewer contacts, four more stops",
        "Target contacts",
        "stops that became successful traversals",
        "Fixed-left and Always HOLD detail",
        "Guard requested no extra view for this case.",
        "Guard's extra view",
        "Measured target force over time",
        "Technical notes",
        "Shared inference and logical time",
        "Logical policy time charges each policy only for the views it would request",
        "accounting comparison, not an end-to-end speedup claim",
        "Reading the sensor images",
        "PRISM-RGB1",
        "What this run can and cannot show",
        "no held-out test",
        "never a recovery",
        "no real-robot safety claim",
        "Data and exports",
        "Sibling files in the same extracted folder",
    ):
        assert phrase in text, phrase


def test_default_selection_targets_first_changed_case() -> None:
    js = _js(_template())
    assert "function isChanged(unit)" in js
    assert "u.go" in js and "g.go" in js
    assert "changedIndex" in js
    assert "selectCase(changedIndex >= 0 ? changedIndex : 0, false);" in js
    assert "case-chip" in js and "aria-pressed" in js
    assert "ArrowRight" in js and "ArrowLeft" in js
    assert "prev-case" in js and "next-case" in js
    assert "case-live" in js and "aria-live" in _template()


def test_chart_uses_actual_samples_without_smoothing() -> None:
    text = _template()
    js = _js(text)
    assert "var DT = 0.002;" in js
    assert "lineTo(" in js
    for smoothing in ("bezierCurveTo", "quadraticCurveTo", "spline", "movingAverage", "smooth"):
        assert smoothing not in js.lower().replace("no smoothing", "").replace("straight segments", "")
    assert "Target normal force (N)" in js
    assert "Time (s)" in js
    assert "Peak " in js
    assert 'role="img"' in text and 'id="force-chart"' in text
    assert 'aria-label="Measured target normal force over time"' in text


def test_responsive_and_print_styles() -> None:
    style = _style(_template())
    assert "@media print" in style
    assert "@page" in style
    assert "break-inside: avoid" in style
    assert "@media (max-width: 760px)" in style
    assert "@media (max-width: 660px)" in style
    assert "grid-template-columns: repeat(2, minmax(0, 1fr))" in style
    assert "overflow-x: auto" in style
    assert "max-width: 100%" in style
    assert "flex-wrap: wrap" in style
    assert "box-sizing: border-box" in style
    assert ".compare-table thead { display: none; }" in style
    assert "prefers-reduced-motion" in style


def test_safe_render_and_empty_states_in_js() -> None:
    js = _js(_template())
    # Missing evidence must not crash: every evidence access is guarded.
    assert "state.evidence[index] || null" in js
    assert "var images = (evidence && evidence.images) || {};" in js
    assert "var measures = (evidence && evidence.measures) || {};" in js
    assert "var forces = (evidence && evidence.forces) || {};" in js
    assert "Base image not available." in js
    assert "Guard requested no extra view for this case." in js
    assert "Force trace not available for this case." in js
    assert "Results data is not embedded in this copy." in _template()
    assert "load-error" in js and ".hidden = false" in js
    assert "validPngUrl" in js and "PNG_RE.test(value)" in js
    # Fixed-left's view is never selected for the displayed extra view.
    assert 'var requested = guardRow.view === "left" || guardRow.view === "right" ? guardRow.view : null;' in js
    assert "rows.fixed.view" not in js

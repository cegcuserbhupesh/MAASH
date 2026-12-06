import html
import json
from pathlib import Path


class PolicyManager:
    def __init__(self, json_path: str) -> None:
        self.json_path = Path(json_path)

    def load_policies(self) -> dict:
        if not self.json_path.exists():
            return {"version": "0.0", "policies": []}
        with self.json_path.open("r", encoding="utf-8-sig") as f:
            return json.load(f)

    def render_html(self) -> str:
        data = self.load_policies()
        items_html = []
        for p in data.get("policies", []):
            items_html.append(
                f"""
                <article style="border:1px solid #cbd5e1;border-radius:8px;padding:12px;margin-bottom:10px;background:#f8fafc;">
                  <div style="font-weight:700;color:#0f172a;">{html.escape(p.get('id', ''))} : {html.escape(p.get('title', ''))}</div>
                  <div style="font-size:12px;color:#475569;margin:4px 0;">Category: {html.escape(p.get('category', ''))}</div>
                  <p style="margin:6px 0 0;color:#1e293b;">{html.escape(p.get('approved_passage', ''))}</p>
                </article>
                """
            )
        joined = "\n".join(items_html) or "<p>No policies loaded.</p>"
        return f"""
        <section id="maash-policies-view" data-version="{html.escape(str(data.get('version', '')))}">
          <h3>Approved Policies and FAQs (v{html.escape(str(data.get('version', '')))})</h3>
          {joined}
        </section>
        """

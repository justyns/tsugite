"""The Terminals nav item counts live ptys while another view is focused."""

from playwright.sync_api import expect

from .helpers import auth_headers


def test_nav_badge_counts_live_terminals_outside_the_terminals_view(
    authenticated_page, base_url, e2e_auth_token, terminal_backend
):
    page = authenticated_page
    headers = auth_headers(e2e_auth_token)
    badge = page.locator('[data-testid="nav-terminals"]').get_by_role("img")

    def spawn():
        resp = page.request.post(f"{base_url}/api/terminals", headers=headers, data={"cmd": "sleep 30"})
        assert resp.ok, resp.text()
        return resp.json()["id"]

    first = spawn()
    page.reload()
    expect(badge).to_have_accessible_name("1 terminal running")

    second = spawn()
    expect(badge).to_have_accessible_name("2 terminals running")

    for terminal_id in (first, second):
        assert page.request.post(f"{base_url}/api/terminals/{terminal_id}/kill", headers=headers).ok
    expect(badge).to_have_count(0)

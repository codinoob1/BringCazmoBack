"""Web tool tests with no network access."""

from tools import web

MWMBL_HTML = """
<html><body>
  <a href="https://example.com/recipe" class="group max-w-full" target="_self">
    <div data-slot="card-title">Pasta <b>recipe</b></div>
    <p data-slot="card-description">A quick tomato pasta.</p>
  </a>
  <a href="/internal" class="group max-w-full" target="_self">
    <div data-slot="card-title">Internal link</div>
    <p data-slot="card-description">Should be ignored.</p>
  </a>
</body></html>
"""


def test_parse_mwmbl_html_extracts_clean_results():
    results = web.parse_mwmbl_html(MWMBL_HTML)

    assert len(results) == 1
    assert results[0].title == "Pasta recipe"
    assert results[0].url == "https://example.com/recipe"
    assert results[0].snippet == "A quick tomato pasta."


def test_search_falls_back_when_duckduckgo_fails():
    def fetch(url, timeout):
        if "duckduckgo" in url:
            raise web.WebToolError("anomaly challenge")
        if "mwmbl" in url:
            return MWMBL_HTML
        raise AssertionError(f"unexpected URL: {url}")

    results = web.search_web_results("pasta", fetch=fetch)

    assert [result.url for result in results] == ["https://example.com/recipe"]


def test_search_web_formats_results_for_a_prompt():
    def fetch(url, timeout):
        return MWMBL_HTML

    text = web.search_web("pasta", fetch=fetch)

    assert 'Web results for "pasta"' in text
    assert "1. Pasta recipe" in text
    assert "A quick tomato pasta." in text
    assert "https://example.com/recipe" in text


def test_all_provider_failures_are_reported():
    def fetch(url, timeout):
        raise web.WebToolError("blocked")

    try:
        web.search_web_results("pasta", fetch=fetch)
    except web.WebToolError as exc:
        message = str(exc)
        assert "DuckDuckGo" in message
        assert "Mwmbl" in message
    else:
        raise AssertionError("all providers failing should raise")

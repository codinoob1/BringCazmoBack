"""Tests for the deterministic command parser and runner."""

from core import personality
from tools import commands
from tools.apps import ToolResult


def test_parse_one_app_command():
    parsed = commands.parse("open Firefox")

    assert parsed is not None
    assert [(action.kind, action.target) for action in parsed.actions] == [
        ("app", "firefox")
    ]
    assert parsed.reply == "Opening Firefox."


def test_parse_multiple_commands():
    parsed = commands.parse("open Firefox and search for cats")

    assert parsed is not None
    assert [(action.kind, action.target) for action in parsed.actions] == [
        ("app", "firefox"),
        ("search", "cats"),
    ]


def test_parse_fuzzy_app_name():
    parsed = commands.parse("open fire fox")

    assert parsed is not None
    assert parsed.actions[0].kind == "app"
    assert parsed.actions[0].target == "firefox"


def test_parse_plain_search_keeps_model_in_the_loop():
    parsed = commands.parse("search for pasta")

    assert parsed is not None
    assert parsed.actions[0].kind == "search"
    assert parsed.actions[0].target == "pasta"


def test_parse_site_search_opens_the_site():
    parsed = commands.parse("search cats on youtube")

    assert parsed is not None
    action = parsed.actions[0]
    assert action.kind == "url"
    assert action.target.startswith("https://www.youtube.com/results?search_query=cats")


def test_parse_website():
    parsed = commands.parse("open github dot com")

    assert parsed is not None
    assert parsed.actions[0].kind == "url"
    assert parsed.actions[0].target == "https://github.com"


def test_parse_full_url():
    parsed = commands.parse("open https://example.com/page")

    assert parsed is not None
    assert parsed.actions[0].kind == "url"
    assert parsed.actions[0].target == "https://example.com/page"


def test_unknown_speech_falls_through():
    assert commands.parse("tell me a joke") is None


def test_missing_search_query_asks_for_one():
    parsed = commands.parse("search for")

    assert parsed is not None
    assert parsed.needs == "search"
    assert "Search for what?" in parsed.reply


def test_run_actions_opens_apps_and_urls():
    parsed = commands.parse("open firefox and open youtube")
    calls = []

    messages, searches = commands.run_actions(
        parsed.actions,
        app_runner=lambda name: (
            calls.append(("app", name)) or ToolResult(True, "Opening Firefox.")
        ),
        url_runner=lambda url: calls.append(("url", url)) or f"Opened {url}.",
    )

    assert calls == [("url", "https://youtube.com")]
    assert messages == ("Opening youtube.",)
    assert searches == ()


def test_run_actions_reports_a_denied_app():
    parsed = commands.parse("open firefox")

    messages, searches = commands.run_actions(
        parsed.actions,
        app_runner=lambda name: ToolResult(False, reason="not_allowed"),
    )

    assert messages[0] in personality.LINES["tool_refused"]
    assert searches == ()


def test_run_actions_reports_a_failed_url():
    parsed = commands.parse("open youtube")

    def fail(url):
        raise RuntimeError("no browser")

    messages, searches = commands.run_actions(parsed.actions, url_runner=fail)

    assert messages[0] in personality.LINES["tool_failed"]
    assert searches == ()

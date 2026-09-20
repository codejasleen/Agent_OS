"""Acting on an element index that has gone stale.

A measured YouTube run observed element [58], then spent 94 seconds in
validate/replan/decide before clicking it. By then the page had re-rendered and
the node carrying that stamp was gone, so the click failed with "element is not
visible".

Refreshing the map alone would be worse than the disease: `observe()` re-stamps
every element in document order, so after a refresh index 58 is whatever now
sits 58th. These tests pin the actual contract - the element is re-found by
identity, and the action runs against the *fresh* map or not at all.
"""

from __future__ import annotations

import uuid

import pytest

from app.services.browser import BrowserError, BrowserSession, element_fingerprint


def raw(index: int, label: str, href: str = "", tag: str = "a") -> dict:
    return {
        "index": index,
        "tag": tag,
        "type": "",
        "role": "",
        "name": "",
        "text": label,
        "placeholder": "",
        "value": "",
        "href": href,
        "required": False,
        "checked": False,
        "landmark": "content",
        "duplicate_of": None,
        "box": {"x": 0, "y": 100, "width": 200, "height": 24},
    }


class FakeLocator:
    def __init__(self, page, selector):
        self.page = page
        self.selector = selector

    @property
    def first(self):
        return self

    async def count(self):
        return 1 if self.selector in self.page.present else 0

    async def scroll_into_view_if_needed(self, timeout=None):
        return None

    async def click(self, *, trial=False, timeout=None, **kw):
        if not trial:
            self.page.clicked.append(self.selector)

    async def dblclick(self, **kw):
        self.page.clicked.append(self.selector)

    async def fill(self, value):
        self.page.filled.append((self.selector, value))

    async def evaluate(self, script):
        return "input"

    async def type(self, value, delay=0):
        self.page.filled.append((self.selector, value))


class FakePage:
    """A page whose element list can be swapped to simulate a re-render."""

    url = "https://www.youtube.com/results?search_query=lofi"

    def __init__(self, elements: list[dict]):
        self.elements = elements
        self.observes = 0
        self.clicked: list[str] = []
        self.filled: list[tuple[str, str]] = []

    @property
    def present(self) -> set[str]:
        return {f'[data-agentos-idx="{e["index"]}"]' for e in self.elements}

    def locator(self, selector):
        return FakeLocator(self, selector)

    async def evaluate(self, script, *args):
        if "out.push" in script:
            self.observes += 1
            return self.elements
        if "pageHeight" in script:
            return {"scrollY": 0, "pageHeight": 4000, "viewportHeight": 800}
        return []

    async def wait_for_load_state(self, *a, **kw):
        return None

    async def screenshot(self, **kw):
        return b"\x89PNG\r\n\x1a\n"

    async def title(self):
        return "lofi - YouTube"


def build(settings, elements):
    session = BrowserSession(str(uuid.uuid4()), settings)
    page = FakePage(elements)
    session._page = page
    return session, page


def results_page() -> list[dict]:
    """A results page where [58] is the video the agent wants."""
    elements = [raw(i, f"chrome {i}", tag="button") for i in range(58)]
    elements.append(raw(58, "1 A.M Study Session [lofi hip hop]", href="/watch?v=lTRiuFIWV54"))
    elements.append(raw(59, "Best of lofi hip hop 2021", href="/watch?v=n61ULEU7CO0"))
    return elements


def age(session, seconds: float) -> None:
    """Backdate the last observation so it reads as `seconds` old."""
    session._observed_at -= seconds


# ------------------------------------------------- fresh maps are left alone


@pytest.mark.asyncio
async def test_a_fresh_observation_is_not_refreshed(settings):
    """Avoid an observation nobody needs - it costs a DOM pass every action."""
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    assert page.observes == 1

    await session.click_index(58)

    assert page.observes == 1, "re-observed while the map was still fresh"
    assert page.clicked == ['[data-agentos-idx="58"]']


@pytest.mark.asyncio
async def test_no_prior_observation_means_nothing_to_refresh(settings):
    session, page = build(settings, results_page())
    await session.click_index(58)
    assert page.observes == 0
    assert page.clicked == ['[data-agentos-idx="58"]']


# ---------------------------------------------- stale maps refresh and remap


@pytest.mark.asyncio
async def test_a_stale_map_is_refreshed_before_acting(settings):
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    age(session, 94)  # the measured gap

    await session.click_index(58)

    assert page.observes == 2, "acted on a 94-second-old element map"
    assert page.clicked == ['[data-agentos-idx="58"]']


@pytest.mark.asyncio
async def test_the_action_uses_the_fresh_index_not_the_stale_one(settings):
    """The heart of it: the page re-rendered and the video moved to [40]."""
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    age(session, 94)

    # The suggestions dropdown closed, so 18 chrome elements vanished and the
    # video the agent chose is now 18 places earlier.
    shifted = [raw(i, f"chrome {i}", tag="button") for i in range(40)]
    shifted.append(raw(40, "1 A.M Study Session [lofi hip hop]", href="/watch?v=lTRiuFIWV54"))
    page.elements = shifted

    await session.click_index(58)

    assert page.clicked == ['[data-agentos-idx="40"]'], (
        "clicked the stale index - whatever inherited the number"
    )


@pytest.mark.asyncio
async def test_typing_also_resolves_against_the_fresh_map(settings):
    """Generic across index actions, not a click-only fix."""
    session, page = build(settings, [raw(0, "junk", tag="button"), raw(1, "Search", tag="input")])
    await session.observe(screenshot=False)
    age(session, 94)

    page.elements = [raw(7, "Search", tag="input")]
    await session.fill_index(1, "lofi")

    assert page.filled == [('[data-agentos-idx="7"]', "lofi")]


@pytest.mark.asyncio
async def test_an_unchanged_page_keeps_the_same_index(settings):
    """A stale clock does not mean a changed page."""
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    age(session, 94)

    await session.click_index(58)

    assert page.clicked == ['[data-agentos-idx="58"]']


# --------------------------------------------------- when it cannot be found


@pytest.mark.asyncio
async def test_a_vanished_element_fails_instead_of_clicking_a_stranger(settings):
    """The measured failure, handled honestly rather than by guessing."""
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    age(session, 94)

    # The video is gone; something else now occupies index 58.
    page.elements = [raw(i, f"other {i}", tag="button") for i in range(60)]

    with pytest.raises(BrowserError) as excinfo:
        await session.click_index(58)

    message = str(excinfo.value)
    assert "Study Session" in message, "the error does not name the element"
    assert "browser_observe" in message, "no recovery path offered"
    assert page.clicked == [], "clicked something after failing to find the target"


@pytest.mark.asyncio
async def test_an_ambiguous_match_refuses_to_guess(settings):
    """Two identical controls: remapping would be a coin flip."""
    session, page = build(settings, [raw(0, "x", tag="button"), raw(1, "More actions", tag="button")])
    await session.observe(screenshot=False)
    age(session, 94)

    page.elements = [
        raw(0, "More actions", tag="button"),
        raw(1, "other", tag="button"),
        raw(2, "More actions", tag="button"),
    ]

    with pytest.raises(BrowserError, match="no longer at that index"):
        await session.click_index(1)
    assert page.clicked == []


@pytest.mark.asyncio
async def test_the_ttl_is_configurable(settings):
    settings.browser_observation_ttl_s = 1.0
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    age(session, 2)

    await session.click_index(58)
    assert page.observes == 2, "the configured TTL was ignored"


# ----------------------------------------------------------- the fingerprint


def test_the_fingerprint_ignores_the_index():
    """Identity must survive re-stamping, which is the whole point."""
    from app.services.browser import PageElement

    before = PageElement(index=58, tag="a", text="Study Session", href="/watch?v=abc")
    after = PageElement(index=40, tag="a", text="Study Session", href="/watch?v=abc")
    assert element_fingerprint(before) == element_fingerprint(after)


def test_the_fingerprint_separates_different_links():
    from app.services.browser import PageElement

    a = PageElement(index=1, tag="a", text="Video", href="/watch?v=aaa")
    b = PageElement(index=1, tag="a", text="Video", href="/watch?v=bbb")
    assert element_fingerprint(a) != element_fingerprint(b)


@pytest.mark.asyncio
async def test_the_refresh_does_not_cost_a_screenshot(settings):
    """A re-resolve needs the element map, not a new frame."""
    session, page = build(settings, results_page())
    await session.observe(screenshot=False)
    age(session, 94)

    shots = []
    original = page.screenshot

    async def counting(**kw):
        shots.append(1)
        return await original(**kw)

    page.screenshot = counting
    await session.click_index(58)

    assert shots == [], "the staleness refresh captured a screenshot"

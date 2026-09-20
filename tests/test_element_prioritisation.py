"""Choosing which 60 elements the model is shown.

A measured YouTube page had 98 interactive elements. Roughly 36 were the
navigation drawer, and about half of those were the same entries counted twice
- an `<a>` and its component wrapper. The search results the agent needed sat
past index 60 and never reached the menu, which cost a `find_element` call, a
failed validation and a re-plan.

The rule is selection, never reordering: indices are assigned in document order
by the DOM pass and are untouched here, so `click_index`, `find_element` and
human input all keep working. The menu simply becomes sparse.
"""

from __future__ import annotations

import pytest

from app.services.browser import (
    CHROME_FLOOR,
    CONTENT_QUOTA,
    DEFAULT_ELEMENT_LIMIT,
    Observation,
    PageElement,
    score_element,
    select_menu_indices,
)


def element(index: int, **overrides) -> PageElement:
    base = {
        "index": index,
        "tag": "a",
        "text": f"element {index}",
        "href": f"/link/{index}",
        "landmark": "content",
        "box": {"x": 0, "y": 100, "width": 200, "height": 24},
    }
    base.update(overrides)
    return PageElement(**base)


def page(counts: dict[str, int], **overrides) -> list[PageElement]:
    """A page with the given number of elements per landmark, in DOM order."""
    elements: list[PageElement] = []
    index = 0
    for landmark, count in counts.items():
        for _ in range(count):
            elements.append(element(index, landmark=landmark, **overrides))
            index += 1
    return elements


def observation_of(elements: list[PageElement], indices: list[int]) -> Observation:
    return Observation(
        url="https://example.com",
        title="Example",
        elements=elements,
        screenshot_b64=None,
        menu_indices=indices,
    )


# ------------------------------------------------------------------ identity


def test_selection_never_renumbers_elements():
    """The index is the identity: `data-agentos-idx` resolves against it."""
    elements = page({"chrome": 40, "content": 40})
    before = [e.index for e in elements]

    selected = select_menu_indices(elements)

    assert [e.index for e in elements] == before, "ranking mutated the indices"
    assert all(i in before for i in selected)
    assert elements[0].index == 0 and elements[-1].index == 79


def test_selection_never_reorders_the_underlying_list():
    elements = page({"chrome": 30, "content": 30})
    identity = [id(e) for e in elements]

    select_menu_indices(elements)

    assert [id(e) for e in elements] == identity, "the elements list was reordered"


def test_selected_indices_are_returned_ascending():
    """The menu must still read like the page, top to bottom."""
    selected = select_menu_indices(page({"chrome": 40, "content": 40}))
    assert selected == sorted(selected)


def test_everything_fits_when_the_page_is_small():
    elements = page({"content": 12})
    assert select_menu_indices(elements) == list(range(12))


def test_an_empty_page_selects_nothing():
    assert select_menu_indices([]) == []


# --------------------------------------------------------------- determinism


def test_the_same_page_always_yields_the_same_menu():
    """Observations must be reproducible; ties break on ascending index."""
    elements = page({"chrome": 50, "content": 50})
    assert select_menu_indices(elements) == select_menu_indices(elements)


def test_ties_break_on_ascending_index():
    """Identical elements differ only by index, so the earlier ones win."""
    elements = [element(i) for i in range(80)]
    assert select_menu_indices(elements) == list(range(DEFAULT_ELEMENT_LIMIT))


# ----------------------------------------------------------- landmark ranking


def test_content_outranks_navigation_chrome():
    """The YouTube case: results past index 60, drawer entries before them."""
    elements = page({"chrome": 58, "content": 40})

    selected = set(select_menu_indices(elements))
    content_indices = {e.index for e in elements if e.landmark == "content"}

    assert content_indices <= selected, "main content was pushed out by chrome"


def test_elements_with_no_landmark_ancestor_count_as_content():
    """Most of the web has no <main>; that must not demote everything."""
    plain = element(0, landmark="content")
    nav = element(1, landmark="chrome")

    assert score_element(plain, modal_present=False) > score_element(
        nav, modal_present=False
    )


def test_form_controls_outrank_chrome():
    form = element(0, landmark="form", tag="input", type="text", text="Email")
    nav = element(1, landmark="chrome")

    assert score_element(form, modal_present=False) > score_element(
        nav, modal_present=False
    )


# --------------------------------------------------------------------- modals


def test_an_open_dialog_takes_the_whole_menu():
    """The Gmail case: compose is role=dialog, its fields were past the cap."""
    elements = page({"chrome": 40, "content": 40})
    elements += [element(80 + i, landmark="modal", text=f"field {i}") for i in range(6)]

    selected = set(select_menu_indices(elements))
    modal_indices = {e.index for e in elements if e.landmark == "modal"}

    assert modal_indices <= selected, "dialog contents were not prioritised"


def test_elements_behind_a_modal_are_demoted():
    """Behind a scrim they are unclickable, so listing them invites failure."""
    behind = element(0, landmark="content")
    inside = element(1, landmark="modal")

    assert score_element(inside, modal_present=True) > score_element(
        behind, modal_present=True
    )
    # Without a modal open, the same content element is not penalised.
    assert score_element(behind, modal_present=False) > score_element(
        behind, modal_present=True
    )


def test_a_small_dialog_still_leaves_room_for_the_page():
    """Only 3 modal elements: the other 57 slots are not wasted."""
    elements = page({"content": 80})
    elements += [element(80 + i, landmark="modal") for i in range(3)]

    selected = select_menu_indices(elements)
    assert len(selected) == DEFAULT_ELEMENT_LIMIT
    assert {80, 81, 82} <= set(selected)


# ------------------------------------------------------------------- quotas


def test_chrome_keeps_its_floor_on_a_content_heavy_page():
    """Navigation must never become unreachable."""
    elements = page({"content": 200, "chrome": 20})

    selected = set(select_menu_indices(elements))
    chrome_shown = {e.index for e in elements if e.landmark == "chrome"} & selected

    assert len(chrome_shown) >= CHROME_FLOOR


def test_content_is_capped_so_chrome_cannot_be_starved():
    elements = page({"content": 200, "chrome": 20})

    selected = set(select_menu_indices(elements))
    content_shown = {e.index for e in elements if e.landmark == "content"} & selected

    assert len(content_shown) <= CONTENT_QUOTA


def test_unused_chrome_quota_goes_to_content():
    """A page with almost no chrome must not waste the reserved slots."""
    elements = page({"content": 200, "chrome": 2})
    selected = select_menu_indices(elements)

    assert len(selected) == DEFAULT_ELEMENT_LIMIT


def test_unused_content_quota_goes_to_chrome():
    elements = page({"content": 5, "chrome": 100})
    selected = select_menu_indices(elements)

    assert len(selected) == DEFAULT_ELEMENT_LIMIT


def test_quotas_scale_with_a_custom_limit():
    """browser_observe can widen the menu; the split scales with it."""
    elements = page({"content": 200, "chrome": 50})

    selected = select_menu_indices(elements, limit=120)
    assert len(selected) == 120

    narrow = select_menu_indices(elements, limit=10)
    assert len(narrow) == 10


# -------------------------------------------------------------- deduplication


def test_a_collapsed_wrapper_loses_its_menu_slot():
    """One control, one slot - the wrapper is still clickable, just unlisted."""
    elements = [
        element(0, text="Home"),
        element(1, text="Home", tag="tp-yt-paper-item", href="", duplicate_of=0),
        element(2, text="Subscriptions"),
    ]
    elements += [element(3 + i, text=f"video {i}") for i in range(60)]

    selected = set(select_menu_indices(elements))

    assert 0 in selected, "the surviving element was dropped instead"
    assert 1 not in selected, "the duplicate wrapper still took a slot"


def test_a_duplicate_is_still_in_the_element_list_and_clickable():
    """Dedup affects the menu only; identity and reachability are untouched."""
    elements = [
        element(0, text="Home"),
        element(1, text="Home", duplicate_of=0),
    ]
    observation = observation_of(elements, select_menu_indices(elements))

    assert len(observation.elements) == 2
    assert observation.elements[1].index == 1, "the duplicate was renumbered"


def test_distinct_controls_sharing_a_label_are_both_kept():
    """Two 'Delete' buttons in a list are not duplicates of one another."""
    elements = [
        element(0, text="Delete", box={"x": 0, "y": 100, "width": 60, "height": 24}),
        element(1, text="Delete", box={"x": 0, "y": 200, "width": 60, "height": 24}),
    ]
    assert select_menu_indices(elements) == [0, 1]


# ------------------------------------------------------- low-value elements


def test_an_unlabelled_element_ranks_below_a_described_one():
    labelled = element(0, text="Watch the video")
    bare = element(1, text="", href="/shorts/abc")

    assert score_element(labelled, modal_present=False) > score_element(
        bare, modal_present=False
    )


def test_a_text_input_outranks_a_plain_link():
    field = element(0, tag="input", type="text", text="Search")
    link = element(1)

    assert score_element(field, modal_present=False) > score_element(
        link, modal_present=False
    )


def test_a_large_control_outranks_a_tiny_icon():
    title = element(0, box={"x": 0, "y": 100, "width": 418, "height": 26})
    icon = element(1, box={"x": 0, "y": 100, "width": 24, "height": 24})

    assert score_element(title, modal_present=False) > score_element(
        icon, modal_present=False
    )


def test_geometry_never_overrides_landmark():
    """A huge banner in the header must not beat a modest content link."""
    banner = element(0, landmark="chrome", box={"x": 0, "y": 0, "width": 1440, "height": 300})
    link = element(1, landmark="content", box={"x": 0, "y": 700, "width": 120, "height": 20})

    assert score_element(link, modal_present=False) > score_element(
        banner, modal_present=False
    )


# ------------------------------------------------------------- kill switch


def test_disabling_ranking_restores_document_order():
    """The fallback must be the previous behaviour exactly."""
    elements = page({"chrome": 80, "content": 40})

    assert select_menu_indices(elements, enabled=False) == list(range(
        DEFAULT_ELEMENT_LIMIT
    ))


def test_the_kill_switch_defaults_to_enabled(settings):
    assert settings.browser_rank_elements is True


@pytest.mark.asyncio
async def test_observe_honours_the_kill_switch(settings):
    """End to end: the flag reaches the selection through `observe`."""
    from app.services.browser import BrowserSession

    raw = [
        {
            "index": i,
            "tag": "a",
            "text": f"element {i}",
            "href": "/x",
            "landmark": "chrome" if i < 80 else "content",
            "box": {"x": 0, "y": 100, "width": 200, "height": 24},
        }
        for i in range(100)
    ]

    class FakePage:
        url = "https://example.com"

        async def evaluate(self, script, *args):
            if "out.push" in script:
                return raw
            if "pageHeight" in script:
                return {"scrollY": 0, "pageHeight": 2400, "viewportHeight": 800}
            return None

        async def title(self):
            return "Example"

    def observe_with(enabled: bool):
        settings.browser_rank_elements = enabled
        session = BrowserSession("switch", settings)
        session._page = FakePage()
        return session

    settings.browser_rank_elements = False
    plain = await observe_with(False).observe(screenshot=False)
    assert plain.menu_indices == list(range(DEFAULT_ELEMENT_LIMIT))

    ranked = await observe_with(True).observe(screenshot=False)
    assert ranked.menu_indices != list(range(DEFAULT_ELEMENT_LIMIT))
    assert {i for i in ranked.menu_indices if i >= 80}, "content was not promoted"


# ------------------------------------------------ sparse menus in the output


def test_the_menu_renders_a_sparse_selection_in_index_order():
    elements = [element(i) for i in range(100)]
    observation = observation_of(elements, [0, 2, 54, 63, 99])

    lines = observation.element_menu().splitlines()

    assert lines[0].startswith("[0]")
    assert lines[1].startswith("[2]")
    assert lines[3].startswith("[63]")
    assert lines[4].startswith("[99]")


def test_the_overflow_line_accounts_for_everything_hidden():
    elements = [element(i) for i in range(100)]
    observation = observation_of(elements, [0, 2, 54])

    menu = observation.element_menu()
    assert "and 97 more" in menu
    assert "find_element" in menu, "no route to the omitted elements"


def test_no_overflow_line_when_everything_is_listed():
    elements = [element(i) for i in range(5)]
    observation = observation_of(elements, [0, 1, 2, 3, 4])
    assert "more" not in observation.element_menu()


def test_an_unranked_observation_falls_back_to_the_prefix():
    """Directly-constructed Observations keep the old behaviour."""
    elements = [element(i) for i in range(80)]
    observation = observation_of(elements, [])

    indices = [
        int(line.split("]")[0][1:])
        for line in observation.element_menu().splitlines()
        if line.startswith("[")
    ]
    assert indices == list(range(DEFAULT_ELEMENT_LIMIT))


def test_element_count_still_reports_the_true_total():
    from app.tools.browser import _observation_result

    elements = [element(i) for i in range(100)]
    result = _observation_result(observation_of(elements, [0, 2, 54]), "s")

    assert result.output["element_count"] == 100
    assert "elements" not in result.output, "the structured array came back"


# ------------------------------------------------------------ real browser


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return False
    try:
        with sync_playwright() as pw:
            return bool(pw.chromium.executable_path)
    except Exception:  # pragma: no cover
        return False


@pytest.mark.skipif(
    not _chromium_available(), reason="Chromium not installed for this Playwright"
)
def test_real_page_landmarks_and_dedup():
    """Runs the collection JS on a real DOM.

    The unit tests above take `landmark` and `duplicate_of` as given; only a
    browser can prove the DOM pass actually computes them. The fixture mirrors
    the measured shape: a navigation region big enough to fill the menu on its
    own, real content behind it, and a wrapper/anchor pair for one control.
    """
    from playwright.sync_api import sync_playwright

    from app.services.browser import (
        COLLECT_ELEMENTS_JS,
        INTERACTIVE_SELECTOR,
        _clean_element,
    )

    nav_links = "".join(f'<a href="/n{i}">Nav entry {i}</a>' for i in range(70))
    main_links = "".join(f'<a href="/m{i}">Main article {i}</a>' for i in range(30))
    # One control emitted twice, as a component wrapper around its anchor -
    # the shape that cost ~18 slots on the measured page.
    wrapper = (
        '<a href="/dup" aria-label="Duplicated" '
        'style="display:block;width:200px;height:40px">'
        '<span role="button" aria-label="Duplicated" '
        'style="display:block;width:200px;height:40px">Duplicated</span></a>'
    )

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            browser_page = browser.new_page(viewport={"width": 1440, "height": 4000})
            browser_page.set_content(
                "<body style='margin:0'>"
                f"<nav style='display:block'>{nav_links}</nav>"
                f"<main style='display:block'>{main_links}{wrapper}</main>"
                "</body>"
            )
            raw = browser_page.evaluate(COLLECT_ELEMENTS_JS, INTERACTIVE_SELECTOR)
        finally:
            browser.close()

    elements = [PageElement(**_clean_element(item)) for item in raw]
    by_label = {e.text: e for e in elements}

    # Landmark ancestry came from the real DOM, not from the fixture.
    assert by_label["Nav entry 0"].landmark == "chrome"
    assert by_label["Main article 0"].landmark == "content"

    # The wrapper/anchor pair collapsed to one menu-eligible control.
    duplicates = [e for e in elements if e.duplicate_of is not None]
    assert len(duplicates) == 1, f"expected one collapsed wrapper, got {len(duplicates)}"
    survivor = next(e for e in elements if e.index == duplicates[0].duplicate_of)
    assert survivor.tag == "a", "the anchor should have survived, not the wrapper"

    # Distinct nav entries share a prefix but not a label: none collapsed.
    assert by_label["Nav entry 1"].duplicate_of is None

    selected = set(select_menu_indices(elements))
    main_indices = {e.index for e in elements if e.landmark == "content"}
    nav_indices = {e.index for e in elements if e.landmark == "chrome"}

    # 70 nav links would have filled the menu twice over in document order.
    assert nav_indices and min(nav_indices) < min(main_indices)
    assert len(main_indices & selected) >= 30, "real content lost to navigation"
    assert len(nav_indices & selected) >= CHROME_FLOOR, "navigation became unreachable"
    assert duplicates[0].index not in selected, "the collapsed wrapper took a slot"

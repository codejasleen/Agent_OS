"""Playwright browser sessions with agent-oriented perception.

The perception model is the part worth explaining. A raw screenshot is not
actionable - a model looking at a picture can say "click the blue Submit
button" but cannot reliably produce pixel coordinates, and coordinates break the
moment the layout shifts. A raw DOM dump is the opposite problem: accurate but
enormous and full of irrelevant structure.

So `observe()` returns both, joined by a stable index:

    * a **screenshot**, optionally annotated with numbered boxes over the
      interactive elements (a "set of marks"), so a vision model can see what it
      is choosing between; and
    * an **element map** - index, tag, role, visible text, placeholder, value,
      bounding box - so the model can choose by meaning.

Both channels are bounded by the same `DEFAULT_ELEMENT_LIMIT`, so the model is
never shown a mark it has no description for.

The agent then acts on `index`, and the index is resolved back to a real DOM
node through a `data-agentos-idx` attribute stamped during the same observation.
Nothing depends on hardcoded coordinates or hardcoded selectors, which is what
makes this work on a site the agent has never seen.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.services.browser_loop import BrowserLoopThread, BrowserSessionProxy
from app.services.net_guard import UrlNotAllowed, assert_url_allowed

logger = logging.getLogger(__name__)

#: Shared by both launch paths so a throwaway and a persistent profile behave
#: identically apart from where their state lives.
BROWSER_ARGS = ["--disable-blink-features=AutomationControlled", "--no-sandbox"]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

#: How many elements the model is shown, in *both* channels of the perception.
#:
#: The two channels must agree. A screenshot mark the element menu does not
#: describe is an index the model can see but cannot identify: it knows
#: something clickable is at [100] but has no tag, role or label for it. A
#: measured Gmail run picked two such indices - [79] on an 80-element page and
#: [100] on a 119-element page, where the menu covered [0]-[59] - and both
#: failed, one on a stale node and one on a `<span role="link">` that cannot be
#: typed into. Every index that *was* in the menu resolved correctly.
#:
#: So this is the single source of truth: `element_menu()` slices by it and
#: `observe()` bounds the marks by it. Callers that raise it (browser_observe's
#: `max_elements`) must raise both together.
DEFAULT_ELEMENT_LIMIT = 60

#: Input kinds the browser panel may forward to the live page. Anything else is
#: refused here rather than handed to Playwright, so the endpoint cannot be used
#: to reach arbitrary page APIs.
HUMAN_INPUT_KINDS = frozenset({"click", "dblclick", "move", "wheel", "type", "key"})

#: Playwright's wording when something is layered over the click target. An open
#: navigation drawer, a cookie banner and a modal dialog all fail this way: they
#: lay a transparent scrim over the page, and Playwright refuses to click
#: through it - correctly, since a real user's click would hit the scrim.
POINTER_INTERCEPT_MARKER = "intercepts pointer events"

#: Budget for the actionability probe that detects an overlay. Long enough for a
#: normal element to settle, short enough that a covered element is reported in
#: seconds rather than burning the full click timeout (30s, twice, measured at
#: 60.7s on a YouTube run) to arrive at a deterministic failure.
OVERLAY_PROBE_TIMEOUT_MS = 2000


def is_pointer_interception(exc: BaseException | str) -> bool:
    """Whether a failure was caused by an overlay covering the target."""
    return POINTER_INTERCEPT_MARKER in str(exc).lower()


def element_fingerprint(element: PageElement) -> tuple[str, ...]:
    """Identity that survives re-indexing.

    `data-agentos-idx` is assigned in document order on every observation, so
    the index is only meaningful against the observation that produced it. This
    is what lets an element be recognised *across* observations: the structural
    facts a re-render preserves, with `href` doing most of the work for links
    and the label for controls.
    """
    return (
        element.tag,
        element.type,
        element.role,
        element.href,
        element.text or element.placeholder or element.name,
    )


# ----------------------------------------------------- element prioritisation
#
# A measured YouTube page had 98 interactive elements, of which roughly 36 were
# the navigation drawer - and about half of those were the same entries counted
# twice, as an <a> and its component wrapper. The search results the agent
# actually needed sat past index 60 and never reached the menu, costing a
# `find_element` call, a failed validation and a re-plan.
#
# The fix is to spend the 60 slots on the most useful elements rather than the
# first 60 in document order. Selection only: indices are assigned in document
# order by COLLECT_ELEMENTS_JS and are never reordered or renumbered here, so
# `click_index`, `find_element` and human input are all untouched. The menu
# simply becomes sparse.

#: Landmark buckets, spread far enough apart that structure dominates every
#: other signal. Anything with no landmark ancestor is page body, i.e. content.
LANDMARK_WEIGHTS = {"modal": 1000, "content": 400, "form": 300, "chrome": 100}

#: When a dialog is open, everything behind it is unclickable - that is exactly
#: the scrim that made a measured run fail. Listing those elements wastes slots
#: and invites the agent to try them.
OUTSIDE_MODAL_PENALTY = -900

#: Enough to drop a collapsed wrapper below everything genuinely distinct,
#: without hiding it if a page somehow consists only of duplicates.
DUPLICATE_PENALTY = -500

#: Of 60 slots, content may take 52 and chrome is guaranteed 8. The floor is
#: the reliability guard: prioritisation must never make Home, search or the
#: account menu unreachable. Unused quota on either side is given to the other.
CONTENT_QUOTA = 52
CHROME_FLOOR = 8


def _affordance_score(element: PageElement) -> int:
    """How actionable the element is, by its own nature."""
    tag, etype, role = element.tag, element.type, element.role
    if etype in ("submit", "reset") or role == "submit":
        return 50
    if tag in ("input", "textarea", "select") or role in (
        "textbox", "combobox", "searchbox"
    ):
        # Covers contenteditable too, which reports as a div with a text role.
        return 60
    if tag == "button" or role == "button":
        return 30
    if tag == "a" and element.href:
        return 25
    return 0


def _label_score(element: PageElement) -> int:
    """An element the agent cannot name is one it cannot reason about."""
    label = element.text or element.placeholder or element.name
    if not label:
        return -40
    return 40 + (10 if 3 <= len(label) <= 80 else 0)


def _geometry_score(element: PageElement) -> int:
    """A weak tiebreaker: bigger and higher is usually more important.

    Deliberately weak, and deliberately not "x < 240 means sidebar" - that is a
    site-specific rule in disguise and breaks on RTL and on layouts with no
    left-hand navigation. Landmark semantics decide; geometry only separates
    elements that already tie.
    """
    box = element.box or {}
    area = max(int(box.get("width", 0)) * int(box.get("height", 0)), 0)
    score = min(int(math.log10(area + 1) * 5), 20) if area else 0
    return score + max(0, 10 - int(box.get("y", 0)) // 100)


def score_element(element: PageElement, *, modal_present: bool) -> int:
    """Total usefulness score. Pure, deterministic, task-independent."""
    score = LANDMARK_WEIGHTS.get(element.landmark, LANDMARK_WEIGHTS["content"])
    if modal_present and element.landmark != "modal":
        score += OUTSIDE_MODAL_PENALTY
    if element.duplicate_of is not None:
        score += DUPLICATE_PENALTY
    return score + _affordance_score(element) + _label_score(element) + _geometry_score(element)


def select_menu_indices(
    elements: list[PageElement],
    *,
    limit: int = DEFAULT_ELEMENT_LIMIT,
    enabled: bool = True,
) -> list[int]:
    """Choose which elements the menu lists, as a set of indices.

    Returned ascending, so the menu still reads in page order and lines up with
    the screenshot top to bottom. `enabled=False` reproduces the previous
    behaviour exactly - the first `limit` elements in document order.
    """
    if not elements:
        return []
    if not enabled:
        return [element.index for element in elements[:limit]]

    modal_present = any(element.landmark == "modal" for element in elements)
    ranked = sorted(
        elements,
        # Ascending index breaks ties, so the same page always yields the same
        # menu - prioritisation must not make observations irreproducible.
        key=lambda element: (-score_element(element, modal_present=modal_present), element.index),
    )

    if modal_present:
        # A dialog owns the page; nothing behind it can be clicked anyway.
        return sorted(element.index for element in ranked[:limit])

    content_cap = max(1, (limit * CONTENT_QUOTA) // DEFAULT_ELEMENT_LIMIT)
    chrome_floor = max(0, min(CHROME_FLOOR, limit - content_cap))

    # Collapsed wrappers are excluded from both quotas: a second line for a
    # control already listed is noise, and worse, it reads as a second control.
    # They remain eligible for the fill pass below, so a page consisting only
    # of duplicates still produces a menu.
    chosen: list[PageElement] = []
    chrome = [e for e in ranked if e.landmark == "chrome" and e.duplicate_of is None]
    content = [e for e in ranked if e.landmark != "chrome" and e.duplicate_of is None]
    chosen.extend(content[:content_cap])
    chosen.extend(chrome[:chrome_floor])

    # Neither side should waste a slot the other could use.
    if len(chosen) < limit:
        taken = {element.index for element in chosen}
        chosen.extend(
            element for element in ranked if element.index not in taken
        )

    return sorted(element.index for element in chosen[:limit])

INTERACTIVE_SELECTOR = (
    'a[href], button, input:not([type="hidden"]), select, textarea, '
    '[role="button"], [role="link"], [role="checkbox"], [role="radio"], '
    '[role="tab"], [role="menuitem"], [role="combobox"], [role="searchbox"], '
    '[onclick], [contenteditable="true"], summary'
)

# Collects visible interactive elements and stamps each with a stable index.
COLLECT_ELEMENTS_JS = """
(selector) => {
  const isVisible = (el) => {
    const rect = el.getBoundingClientRect();
    if (rect.width < 3 || rect.height < 3) return false;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') return false;
    if (parseFloat(style.opacity || '1') < 0.05) return false;
    if (el.disabled) return false;
    if (rect.bottom < 0 || rect.top > window.innerHeight) return false;
    if (rect.right < 0 || rect.left > window.innerWidth) return false;
    return true;
  };

  const label = (el) => {
    const aria = el.getAttribute('aria-label');
    if (aria) return aria.trim();
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      if (el.placeholder) return el.placeholder.trim();
      if (el.id) {
        const lab = document.querySelector('label[for="' + CSS.escape(el.id) + '"]');
        if (lab && lab.innerText) return lab.innerText.trim();
      }
      if (el.name) return el.name.trim();
    }
    const text = (el.innerText || el.value || '').trim();
    if (text) return text;
    const title = el.getAttribute('title');
    return title ? title.trim() : '';
  };

  // Landmark ancestry. This is the web platform's own content/chrome
  // distinction, which is why it needs no per-site knowledge: a navigation
  // drawer is <nav>/role=navigation on YouTube exactly as it is anywhere else.
  // Checked most-specific first; an element with no landmark ancestor is page
  // body, which is content.
  const MODAL = '[role="dialog"],[role="alertdialog"],dialog[open],[aria-modal="true"]';
  const CONTENT = 'main,[role="main"],article';
  const FORM = 'form,[role="form"],[role="search"]';
  const CHROME = 'nav,[role="navigation"],header,[role="banner"],aside,' +
                 '[role="complementary"],footer,[role="contentinfo"]';

  const landmarkOf = (el) => {
    if (el.closest(MODAL)) return 'modal';
    if (el.closest(CONTENT)) return 'content';
    if (el.closest(FORM)) return 'form';
    if (el.closest(CHROME)) return 'chrome';
    return 'content';
  };

  document.querySelectorAll('[data-agentos-idx]').forEach(
    (el) => el.removeAttribute('data-agentos-idx')
  );

  const out = [];
  const nodes = [];
  let index = 0;
  document.querySelectorAll(selector).forEach((el) => {
    if (!isVisible(el)) return;
    const rect = el.getBoundingClientRect();
    el.setAttribute('data-agentos-idx', String(index));
    nodes.push(el);
    out.push({
      landmark: landmarkOf(el),
      duplicate_of: null,
      index: index,
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute('type') || '').toLowerCase(),
      role: el.getAttribute('role') || '',
      name: el.getAttribute('name') || '',
      id: el.id || '',
      text: label(el).slice(0, 160),
      value: (el.value !== undefined && el.type !== 'password' ? String(el.value) : '').slice(0, 120),
      placeholder: el.getAttribute('placeholder') || '',
      href: (el.getAttribute('href') || '').slice(0, 300),
      required: !!el.required,
      checked: el.checked === true,
      box: {
        x: Math.round(rect.x), y: Math.round(rect.y),
        width: Math.round(rect.width), height: Math.round(rect.height)
      }
    });
    index += 1;
  });

  // Collapse wrapper/child pairs describing one control. Component frameworks
  // routinely emit both an <a> and its wrapper, and each pair otherwise costs
  // two menu slots for one action.
  //
  // The conjunction is deliberately narrow: DOM nesting AND near-identical
  // area AND an equal non-empty label. Two "Delete" buttons in a list are
  // neither nested nor co-located, so both survive. Only the menu line is
  // dropped - the element stays in the list and stays clickable.
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      if (out[i].duplicate_of !== null || out[j].duplicate_of !== null) continue;
      const la = out[i].text;
      if (!la || la !== out[j].text) continue;

      const iHasJ = nodes[i].contains(nodes[j]);
      const jHasI = nodes[j].contains(nodes[i]);
      if (!iHasJ && !jHasI) continue;

      const areaI = out[i].box.width * out[i].box.height;
      const areaJ = out[j].box.width * out[j].box.height;
      if (!areaI || !areaJ) continue;
      if (Math.min(areaI, areaJ) / Math.max(areaI, areaJ) < 0.8) continue;

      // Prefer the real link when exactly one is an anchor; otherwise the
      // outer element, which is the one a user would actually hit.
      const iLink = out[i].tag === 'a' && !!out[i].href;
      const jLink = out[j].tag === 'a' && !!out[j].href;
      let keep, drop;
      if (iLink !== jLink) { keep = iLink ? i : j; drop = iLink ? j : i; }
      else { keep = iHasJ ? i : j; drop = iHasJ ? j : i; }
      out[drop].duplicate_of = out[keep].index;
    }
  }
  return out;
}
"""

# Draws numbered overlays so a vision model can see the same indices.
#
# Takes the explicit set of indices the element menu lists, not a count. The
# menu is now a ranked *selection* and so is sparse - [0] [2] [54] [63] - and a
# `idx < limit` rule would mark elements the menu never describes, which is the
# orphan-index defect this alignment exists to prevent.
DRAW_MARKS_JS = """
(indices) => {
  const shown = new Set((indices || []).map(String));
  const existing = document.getElementById('agentos-marks');
  if (existing) existing.remove();
  const layer = document.createElement('div');
  layer.id = 'agentos-marks';
  layer.style.cssText =
    'position:fixed;inset:0;pointer-events:none;z-index:2147483647;';
  const palette = ['#e6194b','#3cb44b','#4363d8','#f58231','#911eb4','#008080'];
  document.querySelectorAll('[data-agentos-idx]').forEach((el) => {
    const idx = el.getAttribute('data-agentos-idx');
    if (!shown.has(idx)) return;
    const rect = el.getBoundingClientRect();
    const colour = palette[parseInt(idx, 10) % palette.length];
    const box = document.createElement('div');
    box.style.cssText =
      'position:fixed;border:2px solid ' + colour + ';left:' + rect.x + 'px;top:' +
      rect.y + 'px;width:' + rect.width + 'px;height:' + rect.height + 'px;';
    const tag = document.createElement('div');
    tag.textContent = idx;
    tag.style.cssText =
      'position:fixed;background:' + colour + ';color:#fff;font:bold 11px sans-serif;' +
      'padding:1px 4px;border-radius:3px;left:' + rect.x + 'px;top:' +
      Math.max(rect.y - 14, 0) + 'px;';
    layer.appendChild(box);
    layer.appendChild(tag);
  });
  document.body.appendChild(layer);
}
"""

CLEAR_MARKS_JS = """
() => {
  const layer = document.getElementById('agentos-marks');
  if (layer) layer.remove();
}
"""

PAGE_TEXT_JS = """
() => {
  const clone = document.body.cloneNode(true);
  clone.querySelectorAll('script,style,noscript,svg,#agentos-marks').forEach(
    (el) => el.remove()
  );
  return clone.innerText;
}
"""


class BrowserError(Exception):
    pass


@dataclass
class PageElement:
    index: int
    tag: str
    text: str = ""
    type: str = ""
    role: str = ""
    name: str = ""
    placeholder: str = ""
    value: str = ""
    href: str = ""
    required: bool = False
    checked: bool = False
    box: dict[str, int] = field(default_factory=dict)

    #: Ranking signals, collected in the same DOM pass as everything else so
    #: they cannot drift from the element they describe. Internal only: neither
    #: appears in `describe()` or `to_dict()`, so the model-facing format is
    #: unchanged and `find_element` behaves exactly as before.
    landmark: str = "content"
    duplicate_of: int | None = None

    def describe(self) -> str:
        """Compact one-line description for the model's element menu."""
        bits = [f"[{self.index}]", self.tag]
        if self.type:
            bits.append(f"type={self.type}")
        if self.role:
            bits.append(f"role={self.role}")
        label = self.text or self.placeholder or self.name
        if label:
            bits.append(f'"{label}"')
        if self.value:
            bits.append(f"value={self.value!r}")
        if self.href and self.tag == "a":
            # Link targets were the one fact the structured serialization
            # carried that this line lacked. Truncated, and only for anchors,
            # so a link-heavy page does not undo the compaction.
            bits.append(f"href={self.href[:80]}")
        if self.required:
            bits.append("required")
        if self.tag == "input" and self.type in ("checkbox", "radio"):
            bits.append("checked" if self.checked else "unchecked")
        return " ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tag": self.tag,
            "type": self.type,
            "role": self.role,
            "name": self.name,
            "text": self.text,
            "placeholder": self.placeholder,
            "value": self.value,
            "href": self.href,
            "required": self.required,
            "box": self.box,
        }


@dataclass
class Observation:
    url: str
    title: str
    elements: list[PageElement]
    screenshot_b64: str | None
    scroll_y: int = 0
    page_height: int = 0
    viewport_height: int = 0

    #: The single source of truth for what the model is shown: the element menu
    #: lists exactly these, and the screenshot marks exactly these. Empty means
    #: "not ranked" - `element_menu` then falls back to the document-order
    #: prefix, which is what a directly-constructed Observation gets.
    menu_indices: list[int] = field(default_factory=list)

    @property
    def at_bottom(self) -> bool:
        return self.scroll_y + self.viewport_height >= self.page_height - 10

    def element_menu(self, limit: int = DEFAULT_ELEMENT_LIMIT) -> str:
        """The compact line-per-element listing sent to the model.

        Rendered in ascending index order, so the menu reads like the page and
        matches the screenshot top to bottom even though the selection is
        ranked. Indices may therefore be sparse - [0] [2] [54] [63] - which the
        overflow line accounts for.
        """
        if not self.elements:
            return "(no interactive elements visible)"

        if self.menu_indices:
            by_index = {element.index: element for element in self.elements}
            shown = [by_index[i] for i in sorted(self.menu_indices) if i in by_index]
        else:
            shown = list(self.elements[:limit])

        lines = [element.describe() for element in shown]
        hidden = len(self.elements) - len(shown)
        if hidden > 0:
            lines.append(
                f"... and {hidden} more interactive elements are on the page but "
                "not listed here; use find_element to locate one by description"
            )
        return "\n".join(lines)


class BrowserSession:
    """One browser context, owned by one task."""

    def __init__(self, task_id: str, settings: Settings) -> None:
        self.task_id = task_id
        self.settings = settings
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._lock = asyncio.Lock()
        #: Live CDP screencast, shared by every viewer of this session. Started
        #: on the first viewer and stopped when the last one leaves, so the
        #: agent pays nothing for it while nobody is watching.
        self._cdp: Any = None
        self._frame_sinks: list[Callable[[str, dict[str, Any]], None]] = []
        #: The observation the current `data-agentos-idx` stamps belong to, and
        #: when it was taken. An index only means anything against the
        #: observation that produced it, so acting on one requires knowing how
        #: old that observation is.
        self._last_observation: Observation | None = None
        self._observed_at: float = 0.0

    @property
    def is_open(self) -> bool:
        """Whether a page is available.

        Reads only local state - never a Playwright object - so it is safe to
        call from a thread other than the browser loop's. It previously called
        `page.is_closed()`, which touches Playwright and is not thread-safe.

        The tradeoff: a page that closes itself (a crash, a `window.close()`)
        is not detected here. That is acceptable because the next operation on
        it raises anyway, and `_require_page` surfaces a clear error.
        """
        return self._page is not None

    async def get_url(self) -> str:
        """Current URL.

        A coroutine rather than a property so it is dispatched onto the browser
        loop, where touching the Playwright page is safe.
        """
        return self._page.url if self._page is not None else ""

    async def page_title(self) -> str:
        return await self._require_page().title()

    def _viewport(self) -> dict[str, int]:
        return {
            "width": self.settings.browser_viewport_width,
            "height": self.settings.browser_viewport_height,
        }

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self.is_open:
            return
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover
            raise BrowserError(
                "playwright is not installed. Run: pip install playwright && "
                "playwright install chromium"
            ) from exc

        try:
            self._playwright = await async_playwright().start()
            profile_dir = self.settings.browser_user_data_dir

            if profile_dir:
                # Persistent profile: cookies and logged-in sessions survive
                # across tasks and restarts, so a site the user signed into by
                # hand stays signed in. `launch_persistent_context` returns the
                # context directly - there is no separate Browser object, which
                # is why `_browser` stays None (close() tolerates that).
                Path(profile_dir).mkdir(parents=True, exist_ok=True)
                self._context = await self._playwright.chromium.launch_persistent_context(
                    profile_dir,
                    headless=self.settings.browser_headless,
                    args=BROWSER_ARGS,
                    viewport=self._viewport(),
                    user_agent=USER_AGENT,
                    java_script_enabled=True,
                )
                # A persistent profile reopens its previous tabs; reuse the
                # first rather than stacking a new one on every task.
                pages = self._context.pages
                self._page = pages[0] if pages else await self._context.new_page()
            else:
                self._browser = await self._playwright.chromium.launch(
                    headless=self.settings.browser_headless,
                    args=BROWSER_ARGS,
                )
                self._context = await self._browser.new_context(
                    viewport=self._viewport(),
                    user_agent=USER_AGENT,
                    java_script_enabled=True,
                )
                self._page = await self._context.new_page()

            self._context.set_default_timeout(self.settings.browser_timeout_ms)
        except Exception as exc:
            # Capture the detail BEFORE cleanup. `close()` tears down the
            # Playwright driver, and formatting the exception afterwards can
            # yield nothing useful.
            #
            # The type name is included deliberately: several failures here
            # carry no message at all - a bare `NotImplementedError()` (raised
            # when the running event loop cannot spawn the driver subprocess,
            # e.g. a Windows SelectorEventLoop) formats as an empty string.
            # Without the type, the trace reads "could not launch the browser:
            # ." and the agent is left to invent a cause.
            detail = str(exc).strip() or "(no message)"
            detail = f"{type(exc).__name__}: {detail}"
            await self.close()
            raise BrowserError(
                f"could not launch the browser: {detail}. "
                "If this is a fresh install, run `playwright install chromium`."
            ) from exc

    async def close(self) -> None:
        # Detach the screencast first: tearing down the context underneath a
        # live CDP session leaves viewers waiting on frames that never come.
        await self.stop_screencast()
        for closer in (
            getattr(self._context, "close", None),
            getattr(self._browser, "close", None),
            getattr(self._playwright, "stop", None),
        ):
            if closer is None:
                continue
            try:
                await closer()
            except Exception:  # pragma: no cover - shutdown best effort
                pass
        self._playwright = self._browser = self._context = self._page = None

    def _require_page(self) -> Any:
        if not self.is_open:
            raise BrowserError(
                "no browser page is open. Call open_browser or navigate_to_url first."
            )
        return self._page

    # ------------------------------------------------------------ actions
    async def navigate(self, url: str) -> str:
        page = self._require_page()
        try:
            safe_url = await assert_url_allowed(url, self.settings)
        except UrlNotAllowed as exc:
            raise BrowserError(str(exc)) from exc

        try:
            await page.goto(safe_url, wait_until="domcontentloaded")
            # Best effort: many pages never reach networkidle (polling, ads).
            with_timeout = page.wait_for_load_state("networkidle", timeout=5000)
            try:
                await with_timeout
            except Exception:
                pass
        except Exception as exc:
            raise BrowserError(f"navigation to {safe_url} failed: {exc}") from exc
        return page.url

    async def observe(
        self,
        *,
        screenshot: bool = True,
        annotate: bool = True,
        mark_limit: int = DEFAULT_ELEMENT_LIMIT,
    ) -> Observation:
        """Perceive the page.

        `mark_limit` bounds the numbered overlays so the screenshot offers the
        model exactly the indices the element menu describes. It must match the
        `element_limit` the caller passes to the menu - see
        `DEFAULT_ELEMENT_LIMIT`.
        """
        page = self._require_page()
        async with self._lock:
            try:
                raw = await page.evaluate(COLLECT_ELEMENTS_JS, INTERACTIVE_SELECTOR)
            except Exception as exc:
                raise BrowserError(f"could not read the page: {exc}") from exc

            elements = [PageElement(**_clean_element(item)) for item in raw]

            # Computed once, here, and used for both channels: the marks below
            # and the menu the tool layer renders. Two independent derivations
            # is how a numbered box without a description gets back in.
            menu_indices = select_menu_indices(
                elements,
                limit=mark_limit,
                enabled=self.settings.browser_rank_elements,
            )

            image_b64: str | None = None
            if screenshot:
                if annotate and elements:
                    await page.evaluate(DRAW_MARKS_JS, menu_indices)
                try:
                    data = await page.screenshot(type="png", full_page=False)
                    image_b64 = base64.b64encode(data).decode("ascii")
                except Exception as exc:  # pragma: no cover
                    logger.warning("screenshot failed: %s", exc)
                finally:
                    if annotate and elements:
                        await page.evaluate(CLEAR_MARKS_JS)

            # `document.body.scrollHeight` alone reports 0 on app-shell sites
            # (YouTube among them) because the body is not the scrolling box -
            # an inner container is. The agent then saw page_height 0 and
            # at_bottom true, i.e. a page it believed could not be scrolled.
            # documentElement is the scrolling element in standards mode; body
            # remains the fallback for quirks-mode documents.
            metrics = await page.evaluate(
                "() => ({ scrollY: Math.round(window.scrollY), "
                "pageHeight: Math.round("
                "document.documentElement.scrollHeight || "
                "document.body.scrollHeight || 0), "
                "viewportHeight: window.innerHeight })"
            )
            title = await page.title()

        observation = Observation(
            url=page.url,
            title=title,
            elements=elements,
            screenshot_b64=image_b64,
            scroll_y=int(metrics.get("scrollY", 0)),
            page_height=int(metrics.get("pageHeight", 0)),
            viewport_height=int(metrics.get("viewportHeight", 0)),
            menu_indices=menu_indices,
        )
        # This observation now owns the stamps on the page. Recorded last so a
        # failed observation leaves the previous (still-valid) one in place.
        self._last_observation = observation
        self._observed_at = time.monotonic()
        return observation

    async def live_screenshot(self) -> str | None:
        """A plain PNG of the current viewport, base64. Read-only.

        Deliberately not `observe()`. Observation re-stamps every element with
        `data-agentos-idx` and draws the set-of-marks overlay - it mutates the
        page the agent is working on. The UI's live view polls this while a task
        is running, so it must leave the page exactly as it found it.
        """
        page = self._require_page()
        async with self._lock:
            data = await page.screenshot(type="png", full_page=False)
        return base64.b64encode(data).decode("ascii")

    # ------------------------------------------------------------ streaming
    @property
    def is_streaming(self) -> bool:
        return self._cdp is not None

    @property
    def viewer_count(self) -> int:
        return len(self._frame_sinks)

    async def start_screencast(
        self, sink: Callable[[str, dict[str, Any]], None]
    ) -> None:
        """Stream live frames of this page to `sink`.

        Uses CDP `Page.startScreencast` against the *existing* page target -
        the same page the agent drives. Nothing new is launched, and unlike
        `page.screenshot()` this costs the agent nothing: Chromium pushes a
        frame when the page changes rather than us polling for one, and the
        frames never touch `self._lock`.

        `sink` is invoked on the browser loop, so it must be cheap and must not
        block. Handing the frame to another loop is the caller's job.

        Frames are requested at the viewport's own size so a frame pixel is a
        page CSS pixel, which is what lets the panel map a click straight back
        onto the page. Chromium may still downscale a large viewport, so each
        frame carries its metadata and the client rescales from that.
        """
        self._frame_sinks.append(sink)
        if self._cdp is not None:
            return  # already streaming; the new viewer just joins the fan-out

        page = self._require_page()
        try:
            self._cdp = await self._context.new_cdp_session(page)
        except Exception as exc:
            self._frame_sinks.remove(sink)
            raise BrowserError(f"could not attach a screencast: {exc}") from exc

        def on_frame(params: dict[str, Any]) -> None:
            data = params.get("data", "")
            metadata = params.get("metadata") or {}
            for target in list(self._frame_sinks):
                try:
                    target(data, metadata)
                except Exception:  # pragma: no cover - a viewer going away
                    logger.debug("screencast sink failed", exc_info=True)
            # Chromium withholds the next frame until this one is acked, which
            # is the backpressure that keeps a slow consumer from queueing an
            # unbounded backlog of stale frames.
            session_id = params.get("sessionId")
            if session_id is None:
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:  # pragma: no cover - not on a loop thread
                logger.debug("screencast frame arrived off-loop; ack skipped")
                return
            loop.create_task(self._ack_frame(session_id))

        self._cdp.on("Page.screencastFrame", on_frame)
        try:
            await self._cdp.send(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": self.settings.browser_stream_quality,
                    "maxWidth": self.settings.browser_viewport_width,
                    "maxHeight": self.settings.browser_viewport_height,
                    "everyNthFrame": 1,
                },
            )
        except Exception as exc:
            await self.stop_screencast(sink)
            raise BrowserError(f"could not start the screencast: {exc}") from exc

    async def _ack_frame(self, session_id: int) -> None:
        cdp = self._cdp
        if cdp is None:
            return
        with contextlib.suppress(Exception):
            await cdp.send("Page.screencastFrameAck", {"sessionId": session_id})

    async def stop_screencast(
        self, sink: Callable[[str, dict[str, Any]], None] | None = None
    ) -> None:
        """Detach one viewer, tearing the screencast down when it was the last.

        Called with no sink it stops the stream outright, which is what
        `close()` needs.
        """
        if sink is not None:
            with contextlib.suppress(ValueError):
                self._frame_sinks.remove(sink)
            if self._frame_sinks:
                return  # other viewers are still watching
        else:
            self._frame_sinks.clear()

        cdp, self._cdp = self._cdp, None
        if cdp is None:
            return
        with contextlib.suppress(Exception):
            await cdp.send("Page.stopScreencast")
        with contextlib.suppress(Exception):
            await cdp.detach()

    async def apply_input(
        self,
        kind: str,
        *,
        x: float | None = None,
        y: float | None = None,
        button: str = "left",
        delta_x: float = 0.0,
        delta_y: float = 0.0,
        text: str = "",
        key: str = "",
        modifiers: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Apply one human input event to the live page.

        This is the human half of a browser both the agent and the user drive.
        It goes to the same Playwright `Page` the agent acts on - dispatched
        onto the same browser loop by `BrowserSessionProxy` - so there is one
        browser, one page, and one page state. Nothing here is simulated
        against the screenshot: the events are real Chromium input, and the
        agent's next `observe()` reads whatever the user just did.

        Coordinates arrive in viewport CSS pixels, which is exactly what the
        screenshot is: `live_screenshot` captures the viewport at the context's
        own size with no device scale factor, so the frontend maps a click on
        the rendered image straight back onto the page.

        Held for the duration of `self._lock`, the same lock `observe()` and
        `live_screenshot()` take. That is the serialization point: a human
        click can never land midway through the agent stamping element indices
        or capturing a frame. It does *not* make human and agent actions
        mutually atomic - agent action methods are deliberately left untouched -
        so a click can still arrive between the agent's observation and its
        next action. That is inherent to a shared browser, and is the point of
        the feature rather than a defect of it.
        """
        if kind not in HUMAN_INPUT_KINDS:
            raise BrowserError(f"unsupported input {kind!r}")

        page = self._require_page()
        async with self._lock:
            try:
                if kind in ("click", "dblclick", "move", "wheel"):
                    px, py = self._clamp_to_viewport(x, y)
                    if kind == "move":
                        await page.mouse.move(px, py)
                    elif kind == "wheel":
                        await page.mouse.move(px, py)
                        await page.mouse.wheel(delta_x, delta_y)
                    else:
                        await page.mouse.click(
                            px, py, button=button, click_count=2 if kind == "dblclick" else 1
                        )
                elif kind == "type":
                    await page.keyboard.type(text, delay=12)
                elif kind == "key":
                    await page.keyboard.press("+".join([*modifiers, key]) if modifiers else key)
            except Exception as exc:
                raise BrowserError(f"could not apply {kind}: {exc}") from exc

            # A pointer move is not an action; settling after every one would
            # make hover tracking unusable.
            if kind != "move":
                await self._settle()

            return {
                "applied": kind,
                "url": page.url,
                "scroll_y": int(await page.evaluate("() => Math.round(window.scrollY)")),
            }

    def _clamp_to_viewport(self, x: float | None, y: float | None) -> tuple[float, float]:
        """Keep pointer events inside the page.

        A click on the letterboxed margin of the rendered image maps outside
        the viewport; Playwright would raise rather than no-op, so pin it to
        the edge instead.
        """
        width = self.settings.browser_viewport_width
        height = self.settings.browser_viewport_height
        return (
            min(max(float(x or 0.0), 0.0), float(width - 1)),
            min(max(float(y or 0.0), 0.0), float(height - 1)),
        )

    async def resolve_index(self, index: int) -> int:
        """Return the index to act on, refreshing a stale element map first.

        The failure this exists for: a measured run observed element [58], then
        spent 94 seconds in validate/replan/decide before clicking it. By then
        YouTube had re-rendered and the node carrying that stamp was gone, so
        the click failed with "element is not visible".

        Refreshing alone would be worse than the disease. `observe()` re-stamps
        every element in document order, so after a refresh index 58 is
        whatever now sits 58th - quite possibly a different control. So the
        element is re-found by identity:

        * fresh observation (within the TTL): act on `index` unchanged, and do
          not pay for an observation nobody needs;
        * stale, and `index` still holds the same element: act on it;
        * stale, and the element moved: remap to its new index, but only when
          the match is unambiguous;
        * otherwise: fail with a message that names the element, rather than
          clicking whatever inherited the number.
        """
        previous = self._last_observation
        if previous is None:
            # Nothing has been observed through this session, so there is no
            # map to be stale. The caller's index came from somewhere else.
            return index

        age = time.monotonic() - self._observed_at
        if age <= self.settings.browser_observation_ttl_s:
            return index

        wanted = next((e for e in previous.elements if e.index == index), None)
        if wanted is None:
            return index  # not from this map either; leave it alone

        target = element_fingerprint(wanted)
        label = wanted.text or wanted.placeholder or wanted.name or wanted.tag
        logger.info(
            "element map is %.1fs old; refreshing before acting on [%s]", age, index
        )
        fresh = await self.observe(screenshot=False, annotate=False)

        current = next((e for e in fresh.elements if e.index == index), None)
        if current is not None and element_fingerprint(current) == target:
            return index

        matches = [e for e in fresh.elements if element_fingerprint(e) == target]
        if len(matches) == 1:
            logger.info("element [%s] %r moved to [%s]", index, label, matches[0].index)
            return matches[0].index

        raise BrowserError(
            f"element [{index}] ({label!r}) is no longer at that index: the page "
            f"changed while the action was being decided "
            f"({len(matches)} matches after refreshing). "
            "Call browser_observe to get a fresh element map before acting."
        )

    async def click_index(self, index: int, *, double: bool = False) -> str:
        page = self._require_page()
        index = await self.resolve_index(index)
        locator = page.locator(f'[data-agentos-idx="{index}"]')
        if await locator.count() == 0:
            raise BrowserError(
                f"element [{index}] is no longer on the page. "
                "Call browser_observe again to refresh the element map."
            )
        target = locator.first
        try:
            await target.scroll_into_view_if_needed(timeout=3000)
            await self._dismiss_blocking_overlay(target, index)
            if double:
                await target.dblclick()
            else:
                await target.click()
        except BrowserError:
            raise
        except Exception as exc:
            raise BrowserError(f"could not click element [{index}]: {exc}") from exc
        await self._settle()
        return page.url

    async def _is_covered(self, target: Any) -> bool:
        """Whether an overlay currently intercepts clicks on `target`.

        A `trial=True` click runs Playwright's full actionability checks -
        including the hit test - without performing the click, so this answers
        the question in a couple of seconds instead of thirty.

        Any other failure returns False: the real click that follows has the
        proper timeout and will report the authoritative error.
        """
        try:
            await target.click(trial=True, timeout=OVERLAY_PROBE_TIMEOUT_MS)
        except Exception as exc:
            return is_pointer_interception(exc)
        return False

    async def _dismiss_blocking_overlay(self, target: Any, index: int) -> None:
        """Clear a modal overlay standing between the agent and its target.

        Escape is the near-universal dismissal for drawers, modals and consent
        banners, and it is pressed *only* once interception has actually been
        observed - pressing it speculatively before every click would close a
        dropdown the agent had deliberately opened a moment earlier.

        If the overlay survives, this fails immediately rather than letting the
        click spend its whole timeout rediscovering a deterministic block.
        """
        if not await self._is_covered(target):
            return

        page = self._require_page()
        logger.info("element [%s] is covered by an overlay; pressing Escape", index)
        with contextlib.suppress(Exception):
            await page.keyboard.press("Escape")
        await asyncio.sleep(0.25)

        if await self._is_covered(target):
            raise BrowserError(
                f"element [{index}] is covered by an overlay that "
                f"{POINTER_INTERCEPT_MARKER}, and Escape did not dismiss it"
            )

    async def click_point(self, x: int, y: int, *, double: bool = False) -> str:
        page = self._require_page()
        try:
            if double:
                await page.mouse.dblclick(x, y)
            else:
                await page.mouse.click(x, y)
        except Exception as exc:
            raise BrowserError(f"could not click at ({x}, {y}): {exc}") from exc
        await self._settle()
        return page.url

    async def fill_index(self, index: int, value: str, *, clear: bool = True) -> None:
        page = self._require_page()
        index = await self.resolve_index(index)
        locator = page.locator(f'[data-agentos-idx="{index}"]')
        if await locator.count() == 0:
            raise BrowserError(
                f"element [{index}] is no longer on the page. Re-observe first."
            )
        target = locator.first
        try:
            await target.scroll_into_view_if_needed(timeout=3000)
            tag = (await target.evaluate("(el) => el.tagName.toLowerCase()")) or ""
            if tag == "select":
                await target.select_option(label=value)
                return
            if clear:
                await target.fill(value)
            else:
                await target.click()
                await target.type(value, delay=15)
        except Exception as exc:
            raise BrowserError(f"could not type into element [{index}]: {exc}") from exc

    async def send_keys(self, text: str) -> None:
        page = self._require_page()
        await page.keyboard.type(text, delay=15)

    async def press_key(self, key: str) -> None:
        page = self._require_page()
        try:
            await page.keyboard.press(key)
        except Exception as exc:
            raise BrowserError(f"could not press key {key!r}: {exc}") from exc
        await self._settle()

    async def scroll(self, direction: str, amount: int | None = None) -> int:
        page = self._require_page()
        viewport = self.settings.browser_viewport_height
        delta = amount if amount is not None else int(viewport * 0.8)

        if direction == "down":
            await page.evaluate("(d) => window.scrollBy(0, d)", delta)
        elif direction == "up":
            await page.evaluate("(d) => window.scrollBy(0, -d)", delta)
        elif direction == "top":
            await page.evaluate("() => window.scrollTo(0, 0)")
        elif direction == "bottom":
            # Same correction as `observe()`'s page height: on app-shell sites
            # the body is not the scrolling box and reports 0, which scrolled
            # to the top instead of the bottom.
            await page.evaluate(
                "() => window.scrollTo(0, "
                "document.documentElement.scrollHeight || "
                "document.body.scrollHeight || 0)"
            )
        else:
            raise BrowserError(
                f"unknown scroll direction {direction!r} (use up/down/top/bottom)"
            )
        await asyncio.sleep(0.4)
        return int(await page.evaluate("() => Math.round(window.scrollY)"))

    async def page_text(self, limit: int = 20_000) -> str:
        page = self._require_page()
        text = await page.evaluate(PAGE_TEXT_JS)
        text = (text or "").strip()
        return text[:limit] + ("\n... [truncated]" if len(text) > limit else "")

    async def submit_form(self, index: int | None) -> str:
        """Submit by clicking a submit control, or by submitting its form."""
        page = self._require_page()
        if index is not None:
            return await self.click_index(index)
        submitted = await page.evaluate(
            """() => {
                const btn = document.querySelector(
                  'button[type="submit"], input[type="submit"]'
                );
                if (btn) { btn.click(); return true; }
                const form = document.querySelector('form');
                if (form) { form.submit(); return true; }
                return false;
            }"""
        )
        if not submitted:
            raise BrowserError(
                "no submit button or form found on the page; "
                "identify the submit control with browser_observe and pass its index"
            )
        await self._settle()
        return page.url

    async def _settle(self) -> None:
        """Give the page a moment to react without hanging on chatty sites."""
        page = self._page
        if page is None:
            return
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        await asyncio.sleep(0.4)


class BrowserSessionManager:
    """Owns browser sessions keyed by task, with a hard concurrency cap.

    Sessions are handed out as `BrowserSessionProxy` objects so every Playwright
    coroutine runs on the dedicated browser loop (see `browser_loop`), while
    this manager's own `asyncio.Lock` stays on the caller's loop where it was
    created.
    """

    def __init__(
        self, settings: Settings, loop_thread: BrowserLoopThread | None = None
    ) -> None:
        self.settings = settings
        self._sessions: dict[str, BrowserSession] = {}
        #: Guards the session map on the MAIN loop. Never dispatched.
        self._lock = asyncio.Lock()
        self._loop_thread = loop_thread or BrowserLoopThread()

    @property
    def loop_thread(self) -> BrowserLoopThread:
        return self._loop_thread

    async def get(self, task_id: str, *, create: bool = True) -> BrowserSessionProxy | None:
        async with self._lock:
            session = self._sessions.get(task_id)
            if session is None:
                if not create:
                    return None
                if len(self._sessions) >= self.settings.browser_max_sessions:
                    # Evict the oldest rather than refusing: an abandoned session
                    # from a finished task should never block a running one.
                    oldest_key = next(iter(self._sessions))
                    await self._close(self._sessions.pop(oldest_key))
                session = BrowserSession(task_id, self.settings)
                self._sessions[task_id] = session
        return BrowserSessionProxy(session, self._loop_thread)

    async def release(self, task_id: str) -> None:
        async with self._lock:
            session = self._sessions.pop(task_id, None)
            remaining = len(self._sessions)

        if session is not None:
            await self._close(session)

        # Nothing left to drive: stop the thread rather than leave it idling.
        # It restarts lazily on the next browser call.
        if remaining == 0:
            await self._stop_loop()

    async def shutdown(self) -> None:
        async with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()

        for session in sessions:
            await self._close(session)
        await self._stop_loop()

    async def _close(self, session: BrowserSession) -> None:
        """Close a session on the browser loop, tolerating a dead browser."""
        if not self._loop_thread.is_running:
            # Nothing was ever launched on it, so there is nothing to tear down.
            return
        with contextlib.suppress(Exception):
            await self._loop_thread.run(session.close())

    async def _stop_loop(self) -> None:
        """Join the browser thread without blocking the caller's loop."""
        if not self._loop_thread.is_running:
            return
        await asyncio.to_thread(self._loop_thread.shutdown)

    @property
    def active_count(self) -> int:
        return len(self._sessions)


def _clean_element(raw: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "index", "tag", "text", "type", "role", "name",
        "placeholder", "value", "href", "required", "checked", "box",
        "landmark", "duplicate_of",
    }
    return {key: value for key, value in raw.items() if key in allowed}

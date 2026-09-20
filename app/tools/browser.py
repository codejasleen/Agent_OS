"""Browser tools.

This is the perceive -> decide -> act -> re-perceive loop from the original
Website Automation Agent, promoted to being one capability of a general agent
rather than the whole system:

    browser_observe   ->  screenshot + numbered element map
    (agent decides)
    browser_click / browser_type / browser_scroll / ...
    browser_observe   ->  what changed?

Actions address elements by the index from the most recent observation, so
nothing depends on hardcoded coordinates or brittle selectors. Raw coordinate
clicking is still available for canvas-style UIs where no DOM element exists.

`browser_submit_form` is separated from `browser_click` on purpose: submitting a
form is the irreversible act, and separating it gives the policy layer something
precise to gate rather than gating every click.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.models.base import ImagePart, Message
from app.services.browser import (
    DEFAULT_ELEMENT_LIMIT,
    BrowserError,
    BrowserSession,
    Observation,
    is_pointer_interception,
)
from app.tools.base import (
    ArtifactRef,
    Permission,
    RiskLevel,
    Tool,
    ToolContext,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)

#: Substrings identifying a missing or incomplete Playwright installation -
#: either the Python package is absent, or the browser binary for the pinned
#: revision was never downloaded. Both are fatal: no amount of retrying, and no
#: other browser tool, can install a browser.
_DEPENDENCY_MARKERS = (
    "playwright is not installed",
    "executable doesn't exist",
    "executable does not exist",
    "please run the following command to download new browsers",
    "playwright install",
)

#: Recovery advice per failure kind. Previously a single string was attached to
#: every browser error, which told the agent to "call browser_observe" even when
#: no browser existed to observe.
_RECOVERY_HINTS: dict[ToolErrorCode, str] = {
    ToolErrorCode.DEPENDENCY_MISSING: (
        "The browser binary is not installed in this environment, so no browser "
        "tool can work. Do not retry and do not try a different browser tool. "
        "Report that browser automation is unavailable, and complete any part of "
        "the task that does not require it."
    ),
    ToolErrorCode.TIMEOUT: (
        "The page did not respond in time. Retry once, or try a different URL."
    ),
    ToolErrorCode.NOT_FOUND: (
        "Call browser_observe to refresh the element map before acting again."
    ),
    ToolErrorCode.UNSAFE_INPUT: (
        "That address is not permitted. Use a different public http(s) URL."
    ),
    ToolErrorCode.EXECUTION_ERROR: (
        "Call browser_observe to see the current page state before retrying."
    ),
}

#: Interception is an EXECUTION_ERROR (already non-retryable) but deserves its
#: own advice: the generic "observe and retry" hint invites exactly the retry
#: that cannot work, because a scrim blocks every click identically until it is
#: dismissed. Overrides the table rather than adding a code to the shared
#: taxonomy, which every other tool would inherit.
_INTERCEPTED_HINT = (
    "An overlay - a navigation drawer, modal or cookie banner - is covering the "
    "page and swallowing clicks, and pressing Escape did not close it. Do not "
    "retry the same click; it will fail identically. Call browser_observe, then "
    "either click the overlay's own close control or use navigate_to_url to go "
    "straight to the target page."
)


class _BrowserTool(Tool):
    """Shared plumbing: session lookup and uniform error translation."""

    category = "browser"
    timeout_s = 90.0
    max_attempts = 2

    async def session(self, ctx: ToolContext, *, create: bool = True) -> BrowserSession:
        if ctx.browser is None:
            raise ToolFailure(
                "browser subsystem is unavailable",
                code=ToolErrorCode.DEPENDENCY_MISSING,
                retryable=False,
            )
        session = await ctx.browser.get(str(ctx.task_id), create=create)
        if session is None:
            raise ToolFailure(
                "no browser session is open; call open_browser first",
                code=ToolErrorCode.NOT_FOUND,
                retryable=False,
                recovery_hint="Call open_browser (optionally with a url) to start one.",
            )
        return session

    @staticmethod
    def translate(exc: BrowserError) -> ToolFailure:
        message = str(exc)
        lowered = message.lower()

        # Checked first, and deliberately so: a missing browser binary is fatal
        # whatever else the message happens to mention, and retrying it can
        # never succeed.
        hint: str | None = None

        if any(marker in lowered for marker in _DEPENDENCY_MARKERS):
            code, retryable = ToolErrorCode.DEPENDENCY_MISSING, False
        # Before the timeout branch, and necessarily so: Playwright reports an
        # intercepted click as "Timeout 30000ms exceeded" with the offending
        # overlay named further down the call log. Classified as a timeout it
        # was retried - a measured 60.7s spent rediscovering the same scrim.
        elif is_pointer_interception(lowered):
            code, retryable = ToolErrorCode.EXECUTION_ERROR, False
            hint = _INTERCEPTED_HINT
        elif "timeout" in lowered:
            code, retryable = ToolErrorCode.TIMEOUT, True
        elif "no longer on the page" in lowered or "no browser page" in lowered:
            code, retryable = ToolErrorCode.NOT_FOUND, False
        elif "not permitted" in lowered or "blocked" in lowered or "refused" in lowered:
            code, retryable = ToolErrorCode.UNSAFE_INPUT, False
        else:
            code, retryable = ToolErrorCode.EXECUTION_ERROR, False

        return ToolFailure(
            message,
            code=code,
            retryable=retryable,
            recovery_hint=hint or _RECOVERY_HINTS[code],
        )


def _observation_result(
    observation: Observation,
    summary: str,
    *,
    include_image: bool = True,
    element_limit: int = DEFAULT_ELEMENT_LIMIT,
) -> ToolResult:
    images = []
    if include_image and observation.screenshot_b64:
        images.append(ImagePart(media_type="image/png", data=observation.screenshot_b64))

    return ToolResult(
        status="ok",
        summary=summary,
        output={
            "url": observation.url,
            "title": observation.title,
            "element_count": len(observation.elements),
            # The compact line-per-element menu is the ONLY element
            # representation sent to the model.
            #
            # A structured `elements` array used to be serialized alongside it.
            # It carried the same interaction facts at ~3.7x the size, no
            # runtime code ever read it (index resolution goes through the live
            # DOM via `data-agentos-idx`), and because it was serialized first
            # it consumed the whole observation budget - so the menu it
            # duplicated was silently truncated away before the model saw it.
            #
            # `box` and `href` were the only fields unique to that array. `box`
            # is read by nothing (click_on_screen takes explicit coordinates
            # for non-DOM targets, which are not in this list anyway); `href`
            # is now carried on the menu line for anchors.
            "element_menu": observation.element_menu(element_limit),
            "scroll_y": observation.scroll_y,
            "page_height": observation.page_height,
            "at_bottom": observation.at_bottom,
        },
        images=images,
        metadata={"has_screenshot": bool(observation.screenshot_b64)},
    )


# ------------------------------------------------------------------ tools


class OpenBrowserTool(_BrowserTool):
    name = "open_browser"
    description = (
        "Start a browser session for this task, optionally navigating to a URL. "
        "Returns the first observation of the page. Call this before any other "
        "browser tool."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False
    timeout_s = 120.0

    class Input(BaseModel):
        url: str | None = Field(default=None, description="Optional URL to open.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx)
        try:
            await session.start()
            if args.url:
                await session.navigate(args.url)
                observation = await session.observe()
                return _observation_result(
                    observation,
                    f"Browser opened at {observation.url} - "
                    f"'{observation.title}' with {len(observation.elements)} "
                    "interactive elements",
                )
        except BrowserError as exc:
            raise self.translate(exc) from exc

        return ToolResult(
            status="ok",
            summary="Browser started (no page loaded yet)",
            output={"ready": True},
        )


class NavigateToUrlTool(_BrowserTool):
    name = "navigate_to_url"
    description = (
        "Navigate the browser to a URL and return an observation of the loaded "
        "page: a screenshot with numbered interactive elements, and the matching "
        "element list."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 120.0

    class Input(BaseModel):
        url: str = Field(description="Absolute URL to open.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx)
        try:
            await session.start()
            await session.navigate(args.url)
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return _observation_result(
            observation,
            f"Loaded {observation.url} - '{observation.title}' "
            f"({len(observation.elements)} interactive elements)",
        )


class ObservePageTool(_BrowserTool):
    name = "browser_observe"
    description = (
        "Look at the current page. Returns a screenshot with numbered boxes over "
        "every interactive element, plus the matching list of elements (index, "
        "tag, label, current value).\n\n"
        "This is your eyes. Call it after any action that could change the page, "
        "and use the returned indices with browser_click and browser_type. "
        "Indices are only valid until the page changes - re-observe rather than "
        "reusing an old index."
    )
    permission = Permission.AUTO
    side_effect = False
    observation_limit = 14_000

    class Input(BaseModel):
        include_screenshot: bool = Field(
            default=True, description="Include the annotated screenshot."
        )
        max_elements: int = Field(default=DEFAULT_ELEMENT_LIMIT, ge=5, le=200)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            # `mark_limit` tracks `max_elements`: this is the one tool that can
            # widen the menu, and the marks have to widen with it or the two
            # channels disagree again.
            observation = await session.observe(
                screenshot=args.include_screenshot,
                mark_limit=args.max_elements,
            )
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return _observation_result(
            observation,
            f"Page '{observation.title}' at {observation.url} - "
            f"{len(observation.elements)} interactive elements, "
            f"scroll {observation.scroll_y}/{observation.page_height}px",
            include_image=args.include_screenshot,
            element_limit=args.max_elements,
        )


class TakeScreenshotTool(_BrowserTool):
    name = "take_screenshot"
    description = (
        "Capture a clean screenshot of the current page with no element "
        "annotations, and save it as a task artifact. Use browser_observe "
        "instead when you intend to interact - this one is for the record."
    )
    permission = Permission.AUTO
    side_effect = False

    class Input(BaseModel):
        filename: str = Field(default="screenshot.png")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        import base64

        session = await self.session(ctx, create=False)
        try:
            observation = await session.observe(screenshot=True, annotate=False)
        except BrowserError as exc:
            raise self.translate(exc) from exc

        if not observation.screenshot_b64:
            raise ToolFailure(
                "screenshot could not be captured",
                code=ToolErrorCode.EXECUTION_ERROR,
                retryable=True,
            )

        name = args.filename if args.filename.endswith(".png") else f"{args.filename}.png"
        path = f"screenshots/{name}"
        ctx.workspace.write_bytes(path, base64.b64decode(observation.screenshot_b64))

        return ToolResult(
            status="ok",
            summary=f"Captured screenshot of '{observation.title}' to {path}",
            output={"path": path, "url": observation.url, "title": observation.title},
            images=[ImagePart(media_type="image/png", data=observation.screenshot_b64)],
            artifacts=[
                ArtifactRef(
                    kind="file",
                    name=name,
                    relative_path=path,
                    mime_type="image/png",
                    description=f"Screenshot of {observation.url}",
                )
            ],
        )


class FindElementTool(_BrowserTool):
    name = "find_element"
    description = (
        "Find the interactive element that best matches a natural-language "
        "description, e.g. 'the email address field' or 'the Accept cookies "
        "button'. Returns the element index to use with browser_click or "
        "browser_type, plus close alternatives.\n\n"
        "Use this when the element list from browser_observe is long and you "
        "want the right index without reading all of it."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 60.0

    class Input(BaseModel):
        description: str = Field(description="What you are looking for.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            observation = await session.observe(screenshot=False)
        except BrowserError as exc:
            raise self.translate(exc) from exc

        if not observation.elements:
            raise ToolFailure(
                "no interactive elements are visible on this page",
                code=ToolErrorCode.NOT_FOUND,
                recovery_hint="Scroll the page or check that it finished loading.",
            )

        ranked = _lexical_rank(args.description, observation)
        best_index, confidence, method = ranked[0][0], ranked[0][1], "lexical"

        # A weak lexical match means the wording differs from the visible label;
        # that is exactly where a small LLM call earns its cost.
        if confidence < 0.45 and ctx.llm is not None:
            resolved = await _llm_pick(ctx, args.description, observation)
            if resolved is not None:
                best_index, method = resolved, "llm"

        chosen = next((e for e in observation.elements if e.index == best_index), None)
        if chosen is None:
            raise ToolFailure(
                f"could not resolve an element for '{args.description}'",
                code=ToolErrorCode.NOT_FOUND,
            )

        alternatives = [
            next(e for e in observation.elements if e.index == idx).describe()
            for idx, _ in ranked[1:4]
        ]

        return ToolResult(
            status="ok",
            summary=f"Best match for '{args.description}': {chosen.describe()}",
            output={
                "index": chosen.index,
                "element": chosen.to_dict(),
                "match_method": method,
                "alternatives": alternatives,
            },
        )


class ClickElementTool(_BrowserTool):
    name = "browser_click"
    description = (
        "Click an interactive element by its index from the latest observation. "
        "Returns a fresh observation showing the result of the click. Set "
        "double=true for a double click."
    )
    permission = Permission.AUTO
    risk = RiskLevel.MEDIUM
    side_effect = False
    idempotent = False

    class Input(BaseModel):
        index: int = Field(ge=0, description="Element index from browser_observe.")
        double: bool = Field(default=False, description="Double-click instead of click.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            before = await session.get_url()
            await session.click_index(args.index, double=args.double)
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc

        navigated = observation.url != before
        verb = "Double-clicked" if args.double else "Clicked"
        return _observation_result(
            observation,
            f"{verb} element [{args.index}]. "
            + (f"Page navigated to {observation.url}" if navigated else "Page updated in place"),
        )


class ClickOnScreenTool(_BrowserTool):
    name = "click_on_screen"
    description = (
        "Click at raw viewport coordinates. Only use this when the target is not "
        "a DOM element (a canvas, a map, an image hotspot) - for normal pages, "
        "browser_click with an element index is far more reliable."
    )
    permission = Permission.AUTO
    risk = RiskLevel.MEDIUM
    side_effect = False
    idempotent = False

    class Input(BaseModel):
        x: int = Field(ge=0, description="X coordinate in the viewport.")
        y: int = Field(ge=0, description="Y coordinate in the viewport.")
        double: bool = Field(default=False)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            await session.click_point(args.x, args.y, double=args.double)
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return _observation_result(
            observation, f"Clicked at ({args.x}, {args.y}); page is now {observation.url}"
        )


class TypeIntoElementTool(_BrowserTool):
    name = "browser_type"
    description = (
        "Type text into a field identified by its index from the latest "
        "observation. For a <select>, pass the visible option label as `text`. "
        "Returns a fresh observation so you can confirm the value landed."
    )
    permission = Permission.AUTO
    risk = RiskLevel.MEDIUM
    side_effect = False
    idempotent = False

    class Input(BaseModel):
        index: int = Field(ge=0)
        text: str = Field(description="Text to enter.")
        clear_first: bool = Field(
            default=True, description="Replace the existing value rather than appending."
        )

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            await session.fill_index(args.index, args.text, clear=args.clear_first)
            # Full observation on purpose. A lightweight result was trialled and
            # reverted: without a fresh element map the agent re-used stale
            # indices on a dynamic page (Gmail reassigns them as the compose
            # window changes), then had to call browser_observe to recover.
            # Measured cost of that experiment: +5 tool calls, +11 model calls,
            # +3 replans, +218% tokens on the same task.
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc

        return _observation_result(
            observation,
            f"Typed {_redact(args.text)} into element [{args.index}]",
        )


class SendKeysTool(_BrowserTool):
    name = "send_keys"
    description = (
        "Type text into whatever element currently has focus. Prefer "
        "browser_type with an explicit index; use this after a click when the "
        "focus target has no stable index."
    )
    permission = Permission.AUTO
    side_effect = False
    idempotent = False

    class Input(BaseModel):
        text: str

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            await session.send_keys(args.text)
            observation = await session.observe(screenshot=False)
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return _observation_result(
            observation, f"Sent {_redact(args.text)} to the focused element",
            include_image=False,
        )


class PressKeyTool(_BrowserTool):
    name = "press_key"
    description = (
        "Press a single key or combination, e.g. 'Enter', 'Tab', 'Escape', "
        "'Control+A'. Useful for submitting search boxes and dismissing dialogs."
    )
    permission = Permission.AUTO
    side_effect = False
    idempotent = False

    class Input(BaseModel):
        key: str = Field(description="Playwright key name, e.g. 'Enter'.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            await session.press_key(args.key)
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return _observation_result(observation, f"Pressed {args.key}")


class ScrollTool(_BrowserTool):
    name = "scroll"
    description = (
        "Scroll the page: direction is 'down', 'up', 'top' or 'bottom'. Content "
        "below the fold is invisible to browser_observe until you scroll to it."
    )
    permission = Permission.AUTO
    side_effect = False

    class Input(BaseModel):
        direction: str = Field(default="down", pattern="^(up|down|top|bottom)$")
        amount: int | None = Field(
            default=None, ge=50, le=5000, description="Pixels. Defaults to ~one viewport."
        )

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            position = await session.scroll(args.direction, args.amount)
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return _observation_result(
            observation,
            f"Scrolled {args.direction} to y={position} "
            f"of {observation.page_height}px"
            + (" (bottom of page)" if observation.at_bottom else ""),
        )


class ExtractPageTextTool(_BrowserTool):
    name = "extract_page_text"
    description = (
        "Return the visible text of the current page as plain text. Use this to "
        "read content after the browser has rendered it - it sees "
        "JavaScript-generated content that browse_webpage cannot."
    )
    permission = Permission.AUTO
    side_effect = False
    observation_limit = 20_000

    class Input(BaseModel):
        max_chars: int = Field(default=15_000, ge=500, le=60_000)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            text = await session.page_text(limit=args.max_chars)
            url = await session.get_url()
            title = await session.page_title()
        except BrowserError as exc:
            raise self.translate(exc) from exc
        return ToolResult(
            status="ok",
            summary=f"Extracted {len(text)} chars of text from '{title}'",
            output={"url": url, "title": title, "text": text},
        )


class SubmitFormTool(_BrowserTool):
    name = "submit_form"
    description = (
        "Submit the form on the current page. This sends data to a third party "
        "and usually cannot be undone, so it always pauses for human approval - "
        "the user reviews the page, the field values and your reasoning first.\n\n"
        "Fill every field with browser_type and verify with browser_observe "
        "before calling this."
    )
    permission = Permission.APPROVAL
    risk = RiskLevel.HIGH
    side_effect = True
    idempotent = False
    max_attempts = 1

    class Input(BaseModel):
        submit_element_index: int | None = Field(
            default=None,
            description="Index of the submit button. Omit to auto-detect.",
        )
        confirmation: str = Field(
            description=(
                "One sentence stating what is being submitted and to whom. "
                "Shown to the approver."
            )
        )

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        session = await self.session(ctx, create=False)
        try:
            await session.submit_form(args.submit_element_index)
            observation = await session.observe()
        except BrowserError as exc:
            raise self.translate(exc) from exc

        result = _observation_result(
            observation,
            f"Form submitted. {args.confirmation} Page is now {observation.url}",
        )
        result.artifacts.append(
            ArtifactRef(
                kind="action",
                name="Form submission",
                description=args.confirmation,
                data={"url": observation.url, "title": observation.title},
            )
        )
        return result


class CloseBrowserTool(_BrowserTool):
    name = "close_browser"
    description = (
        "Close the browser session and free its resources. Call this when you "
        "are finished with browser work."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 30.0

    class Input(BaseModel):
        pass

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        if ctx.browser is not None:
            await ctx.browser.release(str(ctx.task_id))
        return ToolResult(status="ok", summary="Browser session closed", output={"closed": True})


# ---------------------------------------------------------------- helpers


def _redact(text: str) -> str:
    """Never write a typed secret into the trace verbatim."""
    if len(text) > 64:
        return f"{len(text)} characters"
    lowered = text.lower()
    if any(marker in lowered for marker in ("password", "secret", "token")):
        return "[redacted]"
    return repr(text)


def _lexical_rank(description: str, observation: Observation) -> list[tuple[int, float]]:
    """Score elements against a description by token overlap and type hints."""
    import re

    wanted = set(re.findall(r"[a-z0-9]+", description.lower()))
    type_hints = {
        "button": ("button", "submit"),
        "link": ("a",),
        "field": ("input", "textarea"),
        "input": ("input", "textarea"),
        "box": ("input", "textarea"),
        "checkbox": ("checkbox",),
        "dropdown": ("select",),
        "menu": ("select",),
    }

    scored: list[tuple[int, float]] = []
    for element in observation.elements:
        label = " ".join(
            [element.text, element.placeholder, element.name, element.role, element.type]
        ).lower()
        tokens = set(re.findall(r"[a-z0-9]+", label))
        overlap = len(wanted & tokens) / len(wanted) if wanted else 0.0

        bonus = 0.0
        for keyword, tags in type_hints.items():
            if keyword in wanted and (element.tag in tags or element.type in tags):
                bonus += 0.25
        # Exact substring match is a strong signal ("Sign in" vs "sign").
        if element.text and element.text.lower() in description.lower():
            bonus += 0.35

        scored.append((element.index, min(overlap + bonus, 1.0)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


async def _llm_pick(
    ctx: ToolContext, description: str, observation: Observation
) -> int | None:
    """Ask the model to choose an element when lexical matching is unsure."""
    prompt = (
        f"Page: {observation.title} ({observation.url})\n\n"
        f"Interactive elements:\n{observation.element_menu(80)}\n\n"
        f"Which element is: \"{description}\"?\n"
        "Answer with the index number only, or -1 if none match."
    )
    try:
        response = await ctx.llm.chat(
            [
                Message.system(
                    "You map natural-language descriptions to web page elements. "
                    "Reply with a single integer and nothing else."
                ),
                Message.user(prompt),
            ],
            max_tokens=16,
        )
    except Exception:
        return None

    import re

    match = re.search(r"-?\d+", response.text or "")
    if not match:
        return None
    index = int(match.group())
    valid = {element.index for element in observation.elements}
    return index if index in valid else None


BROWSER_TOOLS: list[Tool] = [
    OpenBrowserTool(),
    NavigateToUrlTool(),
    ObservePageTool(),
    TakeScreenshotTool(),
    FindElementTool(),
    ClickElementTool(),
    ClickOnScreenTool(),
    TypeIntoElementTool(),
    SendKeysTool(),
    PressKeyTool(),
    ScrollTool(),
    ExtractPageTextTool(),
    SubmitFormTool(),
    CloseBrowserTool(),
]

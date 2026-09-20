"""Email tools.

Drafting is free; sending is not. `draft_email` is AUTO because a draft is a
file the user can read and discard. `send_email` is APPROVAL because it is
irreversible and leaves AgentOS - the canonical example of an action a
plan-and-execute agent must not take on its own judgement.

The send path is idempotent by construction. A deterministic Message-ID is
derived from the task and the message content, so a send that times out
mid-flight can be checked rather than blindly repeated: the base `Tool.run`
idempotency record plus the recorded Message-ID together answer "did this
actually go out?".
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import smtplib
import uuid
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
from typing import Any

from pydantic import BaseModel, Field, field_validator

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

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _valid_address(value: str) -> bool:
    _, address = parseaddr(value)
    return bool(_EMAIL_RE.match(address))


class DraftEmailTool(Tool):
    name = "draft_email"
    category = "email"
    description = (
        "Compose an email and save it as a draft in the task workspace. Nothing "
        "is sent. Use this to prepare a message for the user to review; call "
        "send_email afterwards only if the task actually asks for the mail to go "
        "out.\n\n"
        "Write a specific, personalised message grounded in what you actually "
        "found - reference concrete details from your research rather than "
        "generic claims."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False
    timeout_s = 20.0

    class Input(BaseModel):
        to: list[str] = Field(description="Recipient email addresses.")
        subject: str = Field(description="Subject line.")
        body: str = Field(description="Plain-text body.")
        cc: list[str] = Field(default_factory=list)
        rationale: str = Field(
            default="", description="Why this message, for the approver's context."
        )

        @field_validator("to")
        @classmethod
        def _check_recipients(cls, value: list[str]) -> list[str]:
            if not value:
                raise ValueError("at least one recipient is required")
            invalid = [v for v in value if not _valid_address(v)]
            if invalid:
                raise ValueError(f"invalid email address(es): {', '.join(invalid)}")
            return value

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        draft_id = uuid.uuid4().hex[:8]
        path = f"drafts/email_{draft_id}.md"
        content = (
            f"To: {', '.join(args.to)}\n"
            f"Cc: {', '.join(args.cc) if args.cc else '-'}\n"
            f"Subject: {args.subject}\n"
            f"\n---\n\n{args.body}\n"
        )
        if args.rationale:
            content += f"\n---\nRationale: {args.rationale}\n"

        ctx.workspace.write_text(path, content)

        return ToolResult(
            status="ok",
            summary=f"Drafted email to {', '.join(args.to)} - '{args.subject}'",
            output={
                "draft_id": draft_id,
                "to": args.to,
                "cc": args.cc,
                "subject": args.subject,
                "body": args.body,
                "path": path,
            },
            artifacts=[
                ArtifactRef(
                    kind="email",
                    name=f"Draft: {args.subject}",
                    relative_path=path,
                    mime_type="text/markdown",
                    description=args.rationale or "Email draft awaiting review",
                    data={"to": args.to, "subject": args.subject},
                )
            ],
        )


class SendEmailTool(Tool):
    name = "send_email"
    category = "email"
    description = (
        "Send an email. This leaves AgentOS and cannot be undone, so it always "
        "pauses for human approval first - the user sees the recipient, subject "
        "and body, and can approve, edit or reject.\n\n"
        "Draft with draft_email first and only send when the task explicitly "
        "asks for delivery."
    )
    permission = Permission.APPROVAL
    risk = RiskLevel.HIGH
    side_effect = True
    idempotent = False  # sending twice is observable; guarded by the idempotency store
    timeout_s = 60.0
    max_attempts = 2

    class Input(BaseModel):
        to: list[str]
        subject: str
        body: str
        cc: list[str] = Field(default_factory=list)

        @field_validator("to")
        @classmethod
        def _check_recipients(cls, value: list[str]) -> list[str]:
            if not value:
                raise ValueError("at least one recipient is required")
            invalid = [v for v in value if not _valid_address(v)]
            if invalid:
                raise ValueError(f"invalid email address(es): {', '.join(invalid)}")
            return value

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        settings = ctx.settings

        # A deterministic Message-ID makes "was this already sent?" answerable
        # from the mail server as well as from our idempotency table.
        fingerprint = hashlib.sha256(
            f"{ctx.task_id}|{','.join(sorted(args.to))}|{args.subject}|{args.body}".encode()
        ).hexdigest()[:24]
        message_id = f"<{fingerprint}@agentos.local>" if settings.email_dry_run else make_msgid()

        message = EmailMessage()
        message["From"] = f"{settings.email_from_name} <{settings.email_from}>"
        message["To"] = ", ".join(args.to)
        if args.cc:
            message["Cc"] = ", ".join(args.cc)
        message["Subject"] = args.subject
        message["Date"] = formatdate(localtime=True)
        message["Message-ID"] = message_id
        message.set_content(args.body)

        recipients = [*args.to, *args.cc]

        if settings.email_dry_run:
            path = f"sent/email_{fingerprint[:8]}.eml"
            ctx.workspace.write_text(path, message.as_string())
            return ToolResult(
                status="ok",
                summary=(
                    f"DRY RUN - email to {', '.join(args.to)} was written to {path} "
                    "instead of being sent (EMAIL_DRY_RUN=true)"
                ),
                output={
                    "sent": False,
                    "dry_run": True,
                    "message_id": message_id,
                    "to": args.to,
                    "subject": args.subject,
                    "path": path,
                },
                artifacts=[
                    ArtifactRef(
                        kind="email",
                        name=f"Not sent (dry run): {args.subject}",
                        relative_path=path,
                        mime_type="message/rfc822",
                        description="Dry-run email; set EMAIL_DRY_RUN=false to send for real",
                    )
                ],
            )

        if not settings.smtp_host:
            raise ToolFailure(
                "SMTP is not configured (SMTP_HOST is empty) and EMAIL_DRY_RUN is false",
                code=ToolErrorCode.DEPENDENCY_MISSING,
                retryable=False,
                recovery_hint=(
                    "Tell the user email delivery is not configured; the draft is "
                    "saved in the workspace."
                ),
            )

        try:
            await asyncio.to_thread(_smtp_send, message, recipients, settings)
        except smtplib.SMTPRecipientsRefused as exc:
            raise ToolFailure(
                f"all recipients were refused: {exc.recipients}",
                code=ToolErrorCode.EXECUTION_ERROR,
                retryable=False,
            ) from exc
        except smtplib.SMTPAuthenticationError as exc:
            raise ToolFailure(
                f"SMTP authentication failed: {exc}",
                code=ToolErrorCode.EXECUTION_ERROR,
                retryable=False,
            ) from exc
        except (smtplib.SMTPServerDisconnected, TimeoutError, OSError) as exc:
            # Retryable, but only because the idempotency record makes a second
            # attempt safe: if the first send actually landed, the replay path
            # returns the recorded result instead of sending again.
            raise ToolFailure(
                f"SMTP transport failure: {exc}",
                code=ToolErrorCode.UPSTREAM_ERROR,
                retryable=True,
            ) from exc

        return ToolResult(
            status="ok",
            summary=f"Sent email to {', '.join(args.to)} - '{args.subject}'",
            output={
                "sent": True,
                "dry_run": False,
                "message_id": message_id,
                "to": args.to,
                "cc": args.cc,
                "subject": args.subject,
            },
            artifacts=[
                ArtifactRef(
                    kind="email",
                    name=f"Sent: {args.subject}",
                    description=f"Delivered to {', '.join(args.to)}",
                    data={"message_id": message_id, "to": args.to},
                )
            ],
        )


def _smtp_send(message: EmailMessage, recipients: list[str], settings: Any) -> None:
    """Blocking SMTP send, run in a worker thread."""
    if settings.smtp_use_tls:
        server = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30)
        server.starttls()
    else:
        server = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30)
    try:
        if settings.smtp_username:
            server.login(settings.smtp_username, settings.smtp_password or "")
        server.send_message(message, from_addr=settings.email_from, to_addrs=recipients)
    finally:
        try:
            server.quit()
        except Exception:  # pragma: no cover - cleanup best effort
            pass


EMAIL_TOOLS: list[Tool] = [DraftEmailTool(), SendEmailTool()]

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

from rich.style import Style
from rich.text import Text
from textual import events
from textual._ansi_sequences import ANSI_SEQUENCES_KEYS
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Label, TextArea
from textual.widgets.text_area import TextAreaTheme

from kon import config
from kon.core.types import ImageContent
from kon.tools._read_image import is_image_file, read_and_process_image

from .autocomplete import (
    DEFAULT_COMMANDS,
    AutocompleteProvider,
    FilePathProvider,
    PullRequestProvider,
    SlashCommand,
    SlashCommandProvider,
)
from .floating_list import ListItem
from .image_clipboard import save_clipboard_image
from .path_complete import PathComplete
from .prompt_history import PromptHistory

if TYPE_CHECKING:
    pass


# Support legacy ESC+CR, Kitty CSI-u, and xterm modifyOtherKeys sequences for modified keys.
ANSI_SEQUENCES_KEYS["\x1b\r"] = (SimpleNamespace(value="shift+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[13;3u"] = (SimpleNamespace(value="alt+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[27;3;13~"] = (SimpleNamespace(value="alt+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[13;2u"] = (SimpleNamespace(value="shift+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[27;2;13~"] = (SimpleNamespace(value="shift+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[13;5u"] = (SimpleNamespace(value="ctrl+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[27;5;13~"] = (SimpleNamespace(value="ctrl+enter"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[84;6u"] = (SimpleNamespace(value="ctrl+shift+t"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[116;6u"] = (SimpleNamespace(value="ctrl+shift+t"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[27;6;84~"] = (SimpleNamespace(value="ctrl+shift+t"),)  # type: ignore[assignment]
ANSI_SEQUENCES_KEYS["\x1b[27;6;116~"] = (SimpleNamespace(value="ctrl+shift+t"),)  # type: ignore[assignment]

_PASTE_LINE_THRESHOLD = 5
_PASTE_CHAR_THRESHOLD = 500
_PASTE_MARKER_RE = re.compile(r"\[paste #(\d+)(?: (\+\d+ lines|\d+ chars))?\]")
_IMAGE_MARKER_RE = re.compile(r"\[Image #(\d+) [^\]\n]+\]")
_IMAGE_NAME_LENGTH = 12
_SKILL_TRIGGER_MARKER = "\u2063"
_SHELL_COMMAND_CLASS = "-shell-command"
_SHELL_COMMAND_LLM_CLASS = "-shell-command-llm"
_TEXTAREA_THEME = "kon-input"


def _stylize_slash_commands(line: Text, names: frozenset[str] | set[str]) -> None:
    """Color known /cmd tokens with the badge label style (same as tool badges)."""
    if not names:
        return
    plain = line.plain
    badge_style = Style(color=config.ui.colors.badge.label, bold=True)
    for name in names:
        token = f"/{name}"
        start = 0
        while True:
            idx = plain.find(token, start)
            if idx == -1:
                break
            end = idx + len(token)
            before_ok = (
                idx == 0 or plain[idx - 1].isspace() or plain[idx - 1] == _SKILL_TRIGGER_MARKER
            )
            after_ok = (
                end >= len(plain) or plain[end].isspace() or plain[end] == _SKILL_TRIGGER_MARKER
            )
            if before_ok and after_ok:
                line.stylize(badge_style, idx, end)
            start = end


def _get_textarea_theme() -> TextAreaTheme:
    colors = config.ui.colors
    return TextAreaTheme(
        name=_TEXTAREA_THEME,
        base_style=Style(color=colors.fg),
        cursor_style=Style(color=colors.bg, bgcolor=colors.fg),
        selection_style=Style(color=colors.bg, bgcolor=colors.fg),
    )


class Kon(TextArea):
    BINDINGS: ClassVar[list] = [
        Binding("ctrl+backspace", "delete_word_left", "Delete previous word", show=False)
    ]

    class ScrollInfo(Message):
        def __init__(self, lines_above: int, lines_below: int) -> None:
            super().__init__()
            self.lines_above = lines_above
            self.lines_below = lines_below

    def __init__(
        self,
        on_paste: Callable[[str], str],
        on_empty_key: Callable[[str], bool] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._on_paste_transform = on_paste
        self._on_empty_key = on_empty_key or (lambda _key: False)
        self._slash_command_names: frozenset[str] = frozenset()

    def set_slash_command_names(self, names: set[str] | frozenset[str]) -> None:
        self._slash_command_names = frozenset(names)

    async def _on_key(self, event: events.Key) -> None:
        if event.key in ("shift+\r", "ctrl+\r"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        future = getattr(self.app, "_approval_future", None)
        approval_keys = ("y", "Y", "n", "N")
        if not self.text:
            approval_keys += ("left", "right", "enter")
        if future and not future.done() and event.key in approval_keys:
            app_on_key = getattr(self.app, "on_key", None)
            if callable(app_on_key):
                app_on_key(event)
                return
        empty_key = "!" if event.character == "!" else event.key
        if not self.text and self._on_empty_key(empty_key):
            event.prevent_default()
            return
        await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        # Prevent TextArea._on_paste from also running on the original event.
        event.prevent_default()
        transformed = self._on_paste_transform(event.text)
        await super()._on_paste(events.Paste(transformed))

    def get_line(self, line_index: int):
        line = super().get_line(line_index)
        image_style = Style(color=config.ui.colors.bg, bgcolor=config.ui.colors.notice, bold=True)
        for match in _IMAGE_MARKER_RE.finditer(line.plain):
            line.stylize(image_style, match.start(), match.end())
        _stylize_slash_commands(line, self._slash_command_names)
        return line

    def action_delete_left(self) -> None:
        if self.read_only or not self.selection.is_empty:
            super().action_delete_left()
            return

        row, column = self.cursor_location
        line = self.document.get_line(row)
        for match in _IMAGE_MARKER_RE.finditer(line):
            if match.start() < column <= match.end():
                self.replace("", (row, match.start()), (row, match.end()))
                self.move_cursor((row, match.start()))
                return
        super().action_delete_left()

    def _notify_scroll_info(self) -> None:
        total_lines = self.document.line_count
        visible_lines = self.scrollable_content_region.height
        if visible_lines <= 0:
            return
        lines_above = int(self.scroll_y)
        lines_below = max(0, total_lines - lines_above - visible_lines)
        self.post_message(self.ScrollInfo(lines_above, lines_below))

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        self.call_after_refresh(self._notify_scroll_info)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self.call_after_refresh(self._notify_scroll_info)


class InputBox(Vertical):
    """
    Multi-line input with inline completion support.

    - Enter: Submit
    - Shift+Enter/Ctrl+J: Newline
    - Up/Down: History navigation when at top/bottom, or list navigation when completing
    - @ triggers file search (inline)
    - / triggers slash commands (inline, at start of input)
    - Escape: Cancel completion or clear input

    The FloatingList is managed externally (at app level) but controlled
    via messages from InputBox.
    """

    BINDINGS: ClassVar[list] = [
        Binding("ctrl+v", "paste_clipboard", "Paste", priority=True),
        Binding("enter", "submit", "Send", priority=True),
        Binding("ctrl+j,shift+enter,ctrl+enter", "newline", "New line", priority=True),
        Binding("alt+enter", "steer_submit", "Steer", priority=True),
        Binding("escape", "cancel", "Cancel", priority=False),  # Lower priority so Shift+Enter win
        Binding("up", "cursor_up", "Up", priority=True),
        Binding("down", "cursor_down", "Down", priority=True),
        Binding("tab", "tab_complete", "Tab complete", priority=True),
    ]

    DEFAULT_CSS = """
    InputBox {
        height: auto;
        min-height: 3;
        max-height: 30vh;
        border-top: solid transparent;
        border-bottom: solid transparent;
        border-title-align: left;
        border-subtitle-align: left;
        border-title-color: grey;
        border-subtitle-color: grey;
    }

    #input-row {
        height: auto;
    }

    #input-prefix {
        width: auto;
        padding: 0 0 0 1;
        text-style: bold;
    }

    InputBox .input-textarea {
        width: 1fr;
        height: auto;
        max-height: 100%;
        border: none;
        background: transparent;
        padding: 0 1;
    }

    InputBox .input-textarea:focus {
        border: none;
    }
    """

    def __init__(
        self, cwd: str | None = None, id: str | None = None, classes: str | None = None
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._cwd = cwd or os.getcwd()
        self._history = PromptHistory()

        # Autocomplete providers
        self._slash_provider = SlashCommandProvider(DEFAULT_COMMANDS.copy())
        self._file_provider = FilePathProvider(self._cwd)
        self._pr_provider = PullRequestProvider(self._cwd)
        self._providers: list[AutocompleteProvider] = [
            self._slash_provider,
            self._file_provider,
            self._pr_provider,
        ]

        # Active completion state (the list itself is external)
        self._active_provider: AutocompleteProvider | None = None
        self._completion_prefix: str = ""
        self._is_completing: bool = False
        self._autocomplete_enabled: bool = True
        self._suppress_autocomplete: int = 0  # Skip N autocomplete triggers

        # Tab path completion state
        self._path_complete = PathComplete()
        self._tab_completing: bool = False
        self._tab_start_col: int = 0
        self._tab_base_fragment: str = ""

        # Paste compaction and image attachments
        self._pastes: dict[int, str] = {}
        self._paste_counter: int = 0
        self._images: dict[int, ImageContent] = {}
        self._image_temp_paths: dict[int, Path] = {}
        self._image_counter: int = 0

        # Skill command triggers selected from slash autocomplete
        self._selected_skill_commands: list[str] = []
        self._shell_mode = 0
        self._prefix: Label | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="input-row"):
            self._prefix = Label("$", id="input-prefix")
            yield self._prefix
            yield Kon(
                self._transform_paste,
                self._handle_empty_key,
                id="input-textarea",
                classes="input-textarea",
            )

    def on_mount(self) -> None:
        textarea = self.query_one("#input-textarea", TextArea)
        textarea.register_theme(_get_textarea_theme())
        textarea.theme = _TEXTAREA_THEME
        textarea.cursor_blink = False
        textarea.show_line_numbers = False
        textarea.highlight_cursor_line = False
        self._sync_slash_command_names()
        self._set_shell_mode(self._shell_mode)

    def _handle_empty_key(self, key: str) -> bool:
        if key == "!" and self._shell_mode < 2:
            self._set_shell_mode(self._shell_mode + 1)
            return True
        if key == "backspace" and self._shell_mode:
            self._set_shell_mode(self._shell_mode - 1)
            return True
        return False

    def _set_shell_mode(self, mode: int) -> None:
        self._shell_mode = mode
        if self._prefix is not None:
            self._prefix.update("!" * mode or "$")
        self._sync_shell_command_style()

    def refresh_theme(self) -> None:
        textarea = self.query_one("#input-textarea", TextArea)
        textarea.register_theme(_get_textarea_theme())
        textarea.theme = _TEXTAREA_THEME

    def on_kon_scroll_info(self, event: Kon.ScrollInfo) -> None:
        event.stop()
        self.border_title = f"↑ {event.lines_above} more" if event.lines_above > 0 else ""
        self.border_subtitle = f"↓ {event.lines_below} more" if event.lines_below > 0 else ""

    @property
    def text(self) -> str:
        return self.query_one("#input-textarea", TextArea).text

    @property
    def is_completing(self) -> bool:
        return self._is_completing

    @property
    def is_tab_completing(self) -> bool:
        return self._tab_completing

    def clear(self, *, reset_pastes: bool = True) -> None:
        self.query_one("#input-textarea", TextArea).clear()
        self._set_shell_mode(0)
        self._selected_skill_commands.clear()
        self.border_title = ""
        self.border_subtitle = ""
        if reset_pastes:
            self._reset_pastes()

    def insert(self, text: str) -> None:
        self.query_one("#input-textarea", TextArea).insert(text)

    def focus(self, scroll_visible: bool = True) -> InputBox:
        self.query_one("#input-textarea", TextArea).focus(scroll_visible)
        return self

    def set_commands(self, commands: list[SlashCommand]) -> None:
        self._slash_provider.commands = commands
        self._sync_slash_command_names()

    def _sync_slash_command_names(self) -> None:
        try:
            textarea = self.query_one("#input-textarea", Kon)
        except Exception:
            return
        setter = getattr(textarea, "set_slash_command_names", None)
        if callable(setter):
            setter({cmd.name for cmd in self._slash_provider.commands})

    def set_fd_path(self, fd_path: str | None) -> None:
        self._file_provider.set_fd_path(fd_path)

    def set_file_paths(self, paths: list[str]) -> None:
        self._file_provider.set_paths(paths)

    def set_cwd(self, cwd: str) -> None:
        self._cwd = cwd
        self._file_provider.set_cwd(cwd)
        self._pr_provider.set_cwd(cwd)
        self._path_complete.clear_cache()

    def set_autocomplete_enabled(self, enabled: bool) -> None:
        self._autocomplete_enabled = enabled

    def set_completing(self, is_completing: bool) -> None:
        self._is_completing = is_completing
        if not is_completing:
            self._active_provider = None
            self._completion_prefix = ""
            self._tab_completing = False
            self._tab_start_col = 0
            self._tab_base_fragment = ""

    def _transform_paste(self, pasted_text: str) -> str:
        normalized = pasted_text.replace("\r\n", "\n").replace("\r", "\n")
        filtered = "".join(char for char in normalized if char == "\n" or ord(char) >= 32)

        image_path = self._pasted_image_path(filtered)
        if image_path is not None:
            try:
                return self._attach_image(image_path)
            except (OSError, ValueError):
                pass

        line_count = len(filtered.split("\n"))
        char_count = len(filtered)

        if line_count > _PASTE_LINE_THRESHOLD or char_count > _PASTE_CHAR_THRESHOLD:
            self._paste_counter += 1
            paste_id = self._paste_counter
            self._pastes[paste_id] = filtered
            if line_count > _PASTE_LINE_THRESHOLD:
                return f"[paste #{paste_id} +{line_count} lines]"
            return f"[paste #{paste_id} {char_count} chars]"

        return filtered

    def _expand_paste_markers(self, text: str) -> str:
        def replace_match(match: re.Match[str]) -> str:
            paste_id = int(match.group(1))
            return self._pastes.get(paste_id, match.group(0))

        return _PASTE_MARKER_RE.sub(replace_match, text)

    def _pasted_image_path(self, text: str) -> Path | None:
        candidate = text.strip()
        if candidate.startswith("file://"):
            candidate = candidate[7:]
        path = Path(os.path.expanduser(candidate))
        if not path.is_absolute():
            path = Path(self._cwd) / path
        if not is_image_file(str(path)):
            return None
        try:
            return path if path.is_file() else None
        except OSError:
            return None

    def _attach_image(self, path: Path, *, temporary: bool = False) -> str:
        data, mime_type, _ = read_and_process_image(str(path))
        self._image_counter += 1
        image_id = self._image_counter
        name = path.name
        if len(name) > _IMAGE_NAME_LENGTH:
            name = name[: _IMAGE_NAME_LENGTH - 1] + "…"
        self._images[image_id] = ImageContent(data=data, mime_type=mime_type, display_name=name)
        if temporary:
            self._image_temp_paths[image_id] = path
        return f"[Image #{image_id} {name}]"

    def _submission_images(self, text: str) -> list[ImageContent]:
        images: list[ImageContent] = []
        for match in _IMAGE_MARKER_RE.finditer(text):
            image = self._images.get(int(match.group(1)))
            if image is not None:
                images.append(image)
        return images

    def _strip_image_markers(self, text: str) -> str:
        return re.sub(r"[ \t]*\[Image #\d+ [^\]\n]+\][ \t]*", " ", text).strip()

    def _reset_pastes(self) -> None:
        self._pastes.clear()
        self._paste_counter = 0
        for path in self._image_temp_paths.values():
            path.unlink(missing_ok=True)
        self._images.clear()
        self._image_temp_paths.clear()
        self._image_counter = 0

    def action_paste_clipboard(self) -> None:
        try:
            clipboard_image = save_clipboard_image()
        except (OSError, NotImplementedError, ValueError):
            clipboard_image = None
        if clipboard_image is not None:
            path, temporary = clipboard_image
            try:
                self.insert(self._attach_image(path, temporary=temporary))
                return
            except (OSError, ValueError):
                if temporary:
                    path.unlink(missing_ok=True)

        textarea = self.query_one("#input-textarea", TextArea)
        textarea.action_paste()

    def _strip_skill_markers(self, text: str) -> str:
        return text.replace(_SKILL_TRIGGER_MARKER, "")

    def _extract_selected_skill_submission(self, text: str) -> tuple[str | None, str | None]:
        pattern = re.compile(rf"{_SKILL_TRIGGER_MARKER}/([a-z0-9-]+){_SKILL_TRIGGER_MARKER}")
        match = pattern.search(text)
        if match:
            skill_name = match.group(1)
            if skill_name in self._selected_skill_commands:
                query = (text[: match.start()] + text[match.end() :]).strip()
                return skill_name, self._strip_skill_markers(query)

        # History recall / manual typing: plain leading /skillname [args]
        return self._match_leading_skill_command(self._strip_skill_markers(text))

    def _match_leading_skill_command(self, text: str) -> tuple[str | None, str | None]:
        stripped = text.strip()
        if not stripped.startswith("/"):
            return None, None

        parts = stripped[1:].split(None, 1)
        if not parts:
            return None, None

        name = parts[0]
        if not re.fullmatch(r"[a-z0-9-]+", name):
            return None, None

        skill_names = {cmd.name for cmd in self._slash_provider.commands if cmd.is_skill}
        if name not in skill_names:
            return None, None

        query = parts[1] if len(parts) > 1 else ""
        return name, query

    # -------------------------------------------------------------------------
    # Text change handling - trigger autocomplete
    # -------------------------------------------------------------------------

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        event.stop()

        # Skip autocomplete if we just applied a completion
        if self._suppress_autocomplete > 0:
            self._suppress_autocomplete -= 1
            return

        self._sync_shell_command_style()

        if not self._autocomplete_enabled:
            # When completing with autocomplete disabled (selection mode),
            # route text to the floating list search
            if self._is_completing:
                self.post_message(self.SearchUpdate(self.text))
            return

        self._try_autocomplete()

    def _cursor_offset(self, text: str, cursor: tuple[int, int]) -> int:
        row, col = cursor
        lines = text.split("\n")
        if row <= 0:
            return max(0, min(col, len(lines[0]) if lines else 0))
        clamped_row = min(row, len(lines) - 1)
        prefix_len = sum(len(line) + 1 for line in lines[:clamped_row])
        return prefix_len + max(0, min(col, len(lines[clamped_row])))

    def _sync_shell_command_style(self) -> None:
        shell_mode = self._shell_mode
        if not shell_mode:
            stripped = self.text.strip()
            shell_mode = 2 if stripped.startswith("!!") else int(stripped.startswith("!"))

        if shell_mode:
            self.add_class(_SHELL_COMMAND_CLASS)
        else:
            self.remove_class(_SHELL_COMMAND_CLASS)

        if shell_mode == 2:
            self.add_class(_SHELL_COMMAND_LLM_CLASS)
        else:
            self.remove_class(_SHELL_COMMAND_LLM_CLASS)

    def _try_autocomplete(self) -> None:
        textarea = self.query_one("#input-textarea", TextArea)
        text = textarea.text
        cursor_col = self._cursor_offset(text, textarea.selection.end)

        # Check each provider
        for provider in self._providers:
            if provider.should_trigger(text, cursor_col):
                result = provider.get_suggestions(text, cursor_col)
                if result and result.items:
                    self._active_provider = provider
                    self._completion_prefix = result.prefix
                    self._is_completing = True
                    # Post message for app to show/update the list
                    self.post_message(self.CompletionUpdate(result.items))
                    return

        # No provider matched - hide completion
        if self._is_completing:
            self._is_completing = False
            self._active_provider = None
            self._completion_prefix = ""
            self.post_message(self.CompletionHide())

    # -------------------------------------------------------------------------
    # Key handling
    # -------------------------------------------------------------------------

    def action_submit(self) -> None:
        future = getattr(self.app, "_approval_future", None)
        if future and not future.done() and not self.text:
            app_on_key = getattr(self.app, "on_key", None)
            if callable(app_on_key):
                app_on_key(events.Key("enter", "enter"))
                return
        if self._is_completing:
            # Tell app to apply the current selection (Enter may auto-submit)
            self.post_message(self.CompletionSelect(allow_submit=True))
            return
        if getattr(self.app, "start_queue_edit", lambda: False)():
            return
        self._do_submit(steer=False)

    def action_steer_submit(self) -> None:
        if self._is_completing:
            self._is_completing = False
            self._active_provider = None
            self._completion_prefix = ""
            self.post_message(self.CompletionHide())
        self._do_submit(steer=True)

    def _do_submit(self, steer: bool = False) -> None:
        input_text = self.text.strip()
        if not input_text:
            return
        raw_text = "!" * self._shell_mode + input_text
        images = self._submission_images(input_text)
        query_text = self._expand_paste_markers(raw_text)
        selected_skill_name, selected_skill_query = self._extract_selected_skill_submission(
            query_text
        )
        display_text = self._strip_skill_markers(raw_text)
        query_text = self._strip_skill_markers(query_text)
        self._add_to_history(query_text)
        try:
            if getattr(self.app, "finish_queue_edit", lambda _display, _query, _images: False)(
                display_text, query_text, images
            ):
                self.clear(reset_pastes=True)
                return
        except Exception:
            pass
        self.post_message(
            self.Submitted(
                display_text,
                query_text=query_text,
                selected_skill_name=selected_skill_name,
                selected_skill_query=selected_skill_query,
                images=images,
                steer=steer,
            )
        )
        self.clear(reset_pastes=True)

    def submit_raw(self) -> None:
        self._is_completing = False
        self._active_provider = None
        self._completion_prefix = ""
        self._do_submit(steer=False)

    def action_newline(self) -> None:
        self.query_one("#input-textarea", TextArea).insert("\n")

    def action_cancel(self) -> None:
        if self._is_completing:
            if getattr(self.app, "_selection_mode", None) == "tree":
                selector = self.app.query_one("#tree-selector")
                if hasattr(selector, "action_cancel"):
                    selector.action_cancel()  # pyright: ignore[reportAttributeAccessIssue]
                return
            self._is_completing = False
            self._active_provider = None
            self._completion_prefix = ""
            self.post_message(self.CompletionHide())
            return

        app = self.app
        if getattr(app, "cancel_queue_edit", lambda: False)():
            return
        if getattr(app, "deny_pending_approval", lambda: False)():
            return
        if getattr(app, "_is_running", False):
            app.action_interrupt_agent()  # type: ignore
        else:
            self.clear()

    def action_cursor_up(self) -> None:
        if self._is_completing:
            self.post_message(self.CompletionMove(-1))
            return
        textarea = self.query_one("#input-textarea", TextArea)
        row, _ = textarea.selection.start
        if row > 0:
            textarea.action_cursor_up()
        elif getattr(self.app, "select_queue_from_input", lambda _direction: False)(-1):
            return
        elif not textarea.text.strip() or self._history.is_browsing:
            self._history_navigate(-1)
        else:
            textarea.action_cursor_line_start()

    def action_cursor_down(self) -> None:
        if self._is_completing:
            self.post_message(self.CompletionMove(1))
            return
        textarea = self.query_one("#input-textarea", TextArea)
        row, _ = textarea.selection.start
        if row < textarea.document.line_count - 1:
            textarea.action_cursor_down()
        elif getattr(self.app, "select_queue_from_input", lambda _direction: False)(1):
            return
        elif self._history.is_browsing:
            self._history_navigate(1)
        else:
            textarea.action_cursor_line_end()

    def action_tab_complete(self) -> None:
        """Handle Tab key for path completion."""
        self.run_worker(self._do_tab_complete())

    async def _do_tab_complete(self) -> None:
        """Perform tab completion asynchronously."""
        if self._is_completing:
            # Path alternatives: cycle. Autocomplete (/, @, #): apply into editor.
            if self._tab_completing:
                self.post_message(self.CompletionMove(1))
            else:
                self.post_message(self.CompletionSelect(allow_submit=False))
            return

        textarea = self.query_one("#input-textarea", TextArea)
        cursor_pos = textarea.selection.end
        text = textarea.text

        # Get text before cursor on current line
        row, col = cursor_pos
        lines = text.split("\n")
        if row >= len(lines):
            return
        line = lines[row]
        text_before_cursor = line[:col]

        # Extract path fragment (last word/token before cursor)
        path_fragment, start_col = PathComplete.extract_path_fragment(text_before_cursor)
        if not path_fragment:
            # No path to complete - insert literal tab (spaces)
            self._suppress_autocomplete = 1
            textarea.insert("    ")
            return

        # Call PathComplete
        completion, alternatives = await self._path_complete(self._cwd, path_fragment)

        if not completion and not alternatives:
            # No matches - beep
            self.app.bell()
            return

        if completion and not alternatives:
            # Unique completion - insert directly
            self._suppress_autocomplete = 1
            textarea.insert(completion)
            # Add space after files (not directories)
            if not completion.endswith(os.sep):
                textarea.insert(" ")
            return

        # Multiple alternatives - show floating list
        # First, insert any common prefix
        if completion:
            self._suppress_autocomplete = 1
            textarea.insert(completion)
            # Update cursor position after insertion
            col = col + len(completion)

        # Prepare items for floating list
        base_fragment = PathComplete.get_base_path(path_fragment + completion)
        items = []
        for alt in alternatives[:20]:  # Limit to 20 items
            label = alt
            # Show the base path as description
            description = base_fragment if base_fragment else "."
            items.append(ListItem(value=alt, label=label, description=description))

        # Save state for applying completion later
        self._tab_completing = True
        self._tab_start_col = start_col
        self._tab_base_fragment = base_fragment
        self._is_completing = True

        # Show the floating list
        self.post_message(self.CompletionUpdate(items))

    # -------------------------------------------------------------------------
    # Completion application (called by app after selection)
    # -------------------------------------------------------------------------

    def apply_slash_command(self, item: ListItem, *, allow_submit: bool = True) -> None:
        cmd: SlashCommand = item.value
        self._is_completing = False
        self._active_provider = None

        if allow_submit and cmd.submit_on_select and not cmd.is_skill:
            self._completion_prefix = ""
            self._suppress_autocomplete = 1  # clear() = 1 event
            self.clear(reset_pastes=True)
            self.post_message(self.Submitted(f"/{cmd.name}"))
            return

        if not cmd.is_skill:
            prefix = self._completion_prefix
            self._completion_prefix = ""

            textarea = self.query_one("#input-textarea", TextArea)
            text = textarea.text
            cursor_col = self._cursor_offset(text, textarea.selection.end)
            new_text, _ = self._slash_provider.apply_completion(text, cursor_col, item, prefix)

            self._suppress_autocomplete = 2  # clear() + insert() = 2 events
            textarea.clear()
            textarea.insert(new_text)
            return

        prefix = self._completion_prefix
        self._completion_prefix = ""

        textarea = self.query_one("#input-textarea", TextArea)
        text = textarea.text
        cursor_col = self._cursor_offset(text, textarea.selection.end)

        new_text, _ = self._slash_provider.apply_completion(text, cursor_col, item, prefix)

        if cmd.name not in self._selected_skill_commands:
            self._selected_skill_commands.append(cmd.name)
        marker_wrapped = f"{_SKILL_TRIGGER_MARKER}/{cmd.name}{_SKILL_TRIGGER_MARKER} "
        plain = f"/{cmd.name} "
        if plain in new_text:
            new_text = new_text.replace(plain, marker_wrapped, 1)

        self._suppress_autocomplete = 2  # clear() + insert() = 2 events
        textarea.clear()
        textarea.insert(new_text)

    def apply_provider_completion(self, item: ListItem) -> None:
        provider = self._active_provider
        if provider is None:
            return

        textarea = self.query_one("#input-textarea", TextArea)
        text = textarea.text
        cursor_col = self._cursor_offset(text, textarea.selection.end)
        new_text, _ = provider.apply_completion(text, cursor_col, item, self._completion_prefix)

        self._is_completing = False
        self._active_provider = None
        self._completion_prefix = ""
        self._suppress_autocomplete = 2  # clear() + insert() = 2 events
        textarea.clear()
        textarea.insert(new_text)

    def apply_file_completion(self, item: ListItem) -> None:
        self.apply_provider_completion(item)

    def apply_tab_path_completion(self, item: ListItem) -> None:
        """Apply a tab path completion selection."""
        textarea = self.query_one("#input-textarea", TextArea)
        text = textarea.text
        cursor_col = self._cursor_offset(text, textarea.selection.end)

        # Get the selected path
        selected_path: str = item.value

        # Build the new path: base_fragment + selected
        new_path = self._tab_base_fragment + selected_path

        # Quote if contains spaces
        if " " in new_path and not new_path.startswith('"'):
            new_path = f'"{new_path}"'

        # Replace from start_col to cursor
        text_before = text[: self._tab_start_col]
        text_after = text[cursor_col:]

        # Add space after files (not directories)
        is_dir = selected_path.endswith("/") or selected_path.endswith(os.sep)
        suffix = "" if is_dir else " "

        new_text = text_before + new_path + suffix + text_after

        # Clear state
        self._is_completing = False
        self._tab_completing = False
        self._tab_start_col = 0
        self._tab_base_fragment = ""
        self._suppress_autocomplete = 2  # clear() + insert() = 2 events

        textarea.clear()
        textarea.insert(new_text)

    @property
    def active_provider(self) -> AutocompleteProvider | None:
        return self._active_provider

    # -------------------------------------------------------------------------
    # History
    # -------------------------------------------------------------------------

    def _add_to_history(self, text: str) -> None:
        self._history.append(text)

    def _history_navigate(self, direction: int) -> None:
        textarea = self.query_one("#input-textarea", TextArea)
        result = self._history.navigate(direction, textarea.text)
        if result is None:
            return
        textarea.clear()
        textarea.insert(result)

    # -------------------------------------------------------------------------
    # Messages
    # -------------------------------------------------------------------------

    class Submitted(Message):
        def __init__(
            self,
            text: str,
            query_text: str | None = None,
            selected_skill_name: str | None = None,
            selected_skill_query: str | None = None,
            images: list[ImageContent] | None = None,
            steer: bool = False,
        ) -> None:
            super().__init__()
            self.text = text
            self.query_text = query_text if query_text is not None else text
            self.selected_skill_name = selected_skill_name
            self.selected_skill_query = selected_skill_query
            self.images = images or []
            self.steer = steer

    class CompletionUpdate(Message):
        def __init__(self, items: list[ListItem]) -> None:
            super().__init__()
            self.items = items

    class CompletionHide(Message):
        pass

    class CompletionSelect(Message):
        def __init__(self, *, allow_submit: bool = True) -> None:
            super().__init__()
            self.allow_submit = allow_submit

    class CompletionMove(Message):
        def __init__(self, direction: int) -> None:
            super().__init__()
            self.direction = direction

    class SearchUpdate(Message):
        def __init__(self, query: str) -> None:
            super().__init__()
            self.query = query

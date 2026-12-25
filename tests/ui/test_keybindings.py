from textual._xterm_parser import XTermParser
from textual.binding import Binding, BindingsMap

from kon.ui.app import Kon


def _binding_key_and_action(binding) -> tuple[str, str]:
    if isinstance(binding, Binding):
        return binding.key, binding.action
    key, action, *_ = binding
    return key, action


def test_thinking_and_permission_mode_keybindings():
    bindings = dict(_binding_key_and_action(binding) for binding in Kon.BINDINGS)

    assert bindings["ctrl+t"] == "cycle_thinking_level"
    assert bindings["ctrl+o"] == "toggle_tool_output"
    assert bindings["ctrl+l"] == "open_response_url"
    assert bindings["ctrl+shift+t"] == "toggle_thinking"
    assert bindings["ctrl+shift+T"] == "toggle_thinking"
    assert bindings["ctrl+T"] == "toggle_thinking"
    assert bindings["shift+tab"] == "cycle_permission_mode"


def test_ctrl_shift_t_windows_and_kitty_sequences_dispatch_toggle_thinking():
    bindings_map = BindingsMap(Kon.BINDINGS)
    parser = XTermParser(debug=False)

    for sequence in ("\x1b[116;6u", "\x1b[84;6u", "\x1b[27;6;84~"):
        events = list(parser._sequence_to_key_events(sequence))
        assert len(events) == 1
        matched = bindings_map.get_bindings_for_key(events[0].key)
        assert any(binding.action == "toggle_thinking" for binding in matched)

    ctrl_t_events = list(parser._sequence_to_key_events("\x1b[116;5u"))
    assert len(ctrl_t_events) == 1
    ctrl_t_matched = bindings_map.get_bindings_for_key(ctrl_t_events[0].key)
    assert any(binding.action == "cycle_thinking_level" for binding in ctrl_t_matched)

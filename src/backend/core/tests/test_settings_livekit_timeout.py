"""Unit tests for the timeouts of LiveKit API calls in the settings."""

from unittest import mock

import pytest

from meet.settings import Test


def test_livekit_api_timeout_zero_is_refused():
    """A zero timeout would fail every LiveKit call, so it stops the settings loading."""
    with mock.patch.object(Test, "LIVEKIT_API_TIMEOUT_SECONDS", 0):
        with pytest.raises(ValueError, match="LIVEKIT_API_TIMEOUT_SECONDS"):
            Test.post_setup()


def test_livekit_create_room_timeout_zero_is_refused():
    """A zero timeout would fail every LiveKit room creation, and with it every
    join, so it stops the settings loading."""
    with mock.patch.object(Test, "LIVEKIT_CREATE_ROOM_TIMEOUT_SECONDS", 0):
        with pytest.raises(
            ValueError, match="LIVEKIT_CREATE_ROOM_TIMEOUT_SECONDS must be at least 1"
        ):
            Test.post_setup()

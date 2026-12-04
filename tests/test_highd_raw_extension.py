import pytest

from crrepairer.utils.highd_raw_extension import (
    HighDRawExtensionError,
    _extension_frame_window,
)


def test_extension_prefers_future_samples():
    assert _extension_frame_window(
        frame_start=100,
        frame_end_before=200,
        downsample=5,
        append_steps=40,
        ego_initial_frame=0,
        ego_final_frame=400,
        backfill_prefix=True,
    ) == (100, 400, 0, 40)


def test_extension_backfills_missing_future_samples():
    assert _extension_frame_window(
        frame_start=100,
        frame_end_before=200,
        downsample=5,
        append_steps=40,
        ego_initial_frame=0,
        ego_final_frame=300,
        backfill_prefix=True,
    ) == (0, 300, 20, 20)


def test_extension_rejects_track_shorter_than_requested_horizon():
    with pytest.raises(HighDRawExtensionError):
        _extension_frame_window(
            frame_start=100,
            frame_end_before=200,
            downsample=5,
            append_steps=40,
            ego_initial_frame=50,
            ego_final_frame=250,
            backfill_prefix=True,
        )


def test_extension_keeps_all_raw_samples_when_partial_is_allowed():
    assert _extension_frame_window(
        frame_start=100,
        frame_end_before=200,
        downsample=5,
        append_steps=40,
        ego_initial_frame=50,
        ego_final_frame=250,
        backfill_prefix=True,
        require_full=False,
    ) == (50, 250, 10, 10)


def test_extension_without_backfill_preserves_original_start():
    assert _extension_frame_window(
        frame_start=100,
        frame_end_before=200,
        downsample=5,
        append_steps=40,
        ego_initial_frame=0,
        ego_final_frame=300,
        backfill_prefix=False,
    ) == (100, 300, 0, 20)

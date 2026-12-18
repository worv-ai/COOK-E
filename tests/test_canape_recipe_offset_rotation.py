"""A valid recipe offset must stay valid when the plate coordinate frame rotates."""
import numpy as np
import pytest

from scripts.run.canape.visible_stack.stack_alignment import (
    AlignmentRejected, validate_reference_offsets,
)


def test_boundary_offset_survives_all_yaw_angles():
    for angle in np.linspace(-np.pi, np.pi, 1001):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        validate_reference_offsets({'shrimp': rotation @ np.array([0., -.012])})


@pytest.mark.parametrize('offset', [(0., .012000001), (.02, 0.),
                                    (float('nan'), 0.), (float('inf'), 0.), (0., 0., 0.)])
def test_invalid_offsets_remain_rejected(offset):
    with pytest.raises(AlignmentRejected):
        validate_reference_offsets({'shrimp': offset})

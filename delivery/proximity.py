"""Short-range braking based on local surface and neighbor measurements."""

import numpy as np


def surface_returns(position, boxes, limit=1.2):
    """Simulated closest-surface returns, in offsets from one drone."""
    for low, high in boxes:
        closest = np.clip(position, low, high)
        delta = position - closest
        distance = np.linalg.norm(delta)
        if distance >= limit:
            continue
        if distance > 1e-8:
            yield delta / distance, distance
        else:
            # A newly placed block can overlap the sensor before the first tick.
            gaps = np.r_[position - low, high - position]
            face = gaps.argmin()
            yield np.eye(3)[face % 3] * (-1 if face < 3 else 1), -gaps[face]


def limit_approach(acceleration, normal, distance, closing, minimum, margin=0.0):
    """Keep enough clearance to brake and push outward if already too close."""
    free = distance - minimum - margin
    safe_speed = min(3.0 * max(free, 0), np.sqrt(2 * 2.5 * max(free, 0)))
    normal_accel = np.dot(acceleration, normal)
    forecast_closing = closing + 0.05 * max(-normal_accel, 0)
    required = 7.0 * (forecast_closing - safe_speed) + 16 * max(-free, 0)
    if free < 0 or forecast_closing > 0:
        if required > normal_accel:
            return acceleration + normal * (required - normal_accel)
    return acceleration


def protect(acceleration, positions, velocities, boxes, wall_distance, peer_distance):
    guarded = acceleration.copy()
    wall_ranges = np.full(len(positions), 1.2)
    peer_ranges = np.full(len(positions), np.inf)
    active = np.zeros(len(positions), dtype=bool)
    for i, (position, velocity) in enumerate(zip(positions, velocities, strict=True)):
        for normal, distance in surface_returns(position, boxes):
            wall_ranges[i] = min(wall_ranges[i], distance)
            guarded[i] = limit_approach(guarded[i], normal, distance, -velocity @ normal, wall_distance)
        for j in range(len(positions)):
            if j == i:
                continue
            offset = position - positions[j]
            distance = np.linalg.norm(offset)
            peer_ranges[i] = min(peer_ranges[i], distance)
            if distance >= peer_distance + 0.30:
                continue
            normal = offset / distance if distance > 1e-8 else np.array([0, 0, 1 if i < j else -1])
            # Relative range rate is the only velocity information needed about a neighbor.
            closing = -(velocity - velocities[j]) @ normal
            guarded[i] = limit_approach(guarded[i], normal, distance, closing / 2, peer_distance, 0.04)
        active[i] = np.linalg.norm(guarded[i] - acceleration[i]) > 1e-5
    return guarded, wall_ranges, peer_ranges, active

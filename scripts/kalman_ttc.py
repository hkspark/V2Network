def compute_ttc_criticality(distance, ttc, closing_speed):

    # Criticality conditions
    is_critical = (
        distance < MAX_CRITICALITY_RANGE
        and math.isfinite(ttc)
        and ttc < TTC_HORIZON
    )

    # Normalize distance score
    distance_score = max(
        0.0,
        min(1.0, 1.0 - (distance / MAX_CRITICALITY_RANGE))
    )

    # Normalize TTC score
    if math.isfinite(ttc):
        ttc_score = max(
            0.0,
            min(1.0, 1.0 - (ttc / TTC_HORIZON))
        )
    else:
        ttc_score = 0.0

    # Normalize closing speed score
    closing_score = max(
        0.0,
        min(1.0, closing_speed / MAX_CLOSING_SPEED_MPS)
    )

    # Composite criticality score
    criticality = (
        0.50 * ttc_score
        + 0.30 * distance_score
        + 0.20 * closing_score
    )

    return is_critical, criticality

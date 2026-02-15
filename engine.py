def calculate_attention(face_present, gaze_centered, phone_detected):
    """
    Score Formula (At):
    0.4 * Gaze + 0.3 * (No Phone) + 0.3 * Presence
    """
    p_val = 1.0 if face_present else 0.0
    g_val = 1.0 if gaze_centered else 0.0
    # Score is 1.0 if phone is NOT present
    ph_val = 0.0 if phone_detected else 1.0
    
    score = (0.4 * g_val) + (0.3 * ph_val) + (0.3 * p_val)
    
    # XAI: Explain the reason for the score
    if not face_present:
        reason = "User Not Detected"
    elif phone_detected:
        reason = "Phone Detected"
    elif not gaze_centered:
        reason = "Looking Away"
    else:
        reason = "Focused"
        
    return round(score, 2), reason
"""Discrete img2img schedule policy shared by the renderer and tests."""
import math
import numbers

def validate_strength(strength, steps):
    if isinstance(strength, bool) or not isinstance(strength, numbers.Real):
        raise ValueError('strength must be a finite number in [0, 1]')
    strength = float(strength)
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('strength must be a finite number in [0, 1]')
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('num_inference_steps must be a positive integer')
    if 0 < strength < 1 and int(steps * strength) < 1:
        raise ValueError('strength too small for this step budget; increase steps or use strength=0')
    return strength

def schedule_start(strength, steps):
    strength = validate_strength(strength, steps)
    count = min(int(steps * strength), steps)
    return steps - count, count

# ==========================================================
# Helper Functions
# ==========================================================

def risk_level(probability):

    if probability < 0.30:
        return "🟢 Low Risk"

    elif probability < 0.70:
        return "🟠 Moderate Risk"

    else:
        return "🔴 High Risk"


def probability_to_percent(prob):

    return round(prob * 100, 2)
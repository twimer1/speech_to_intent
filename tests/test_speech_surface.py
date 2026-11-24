from speech_to_intent.speech.speech_surface import render_speech_surface

def test_hz_is_rendered_as_hertz():
    r = {"text": "Set the filter to 120 Hz.", "cutoff_hz": 120, "intent": "SET_FILTER"}
    assert render_speech_surface(r) == "Set the filter to one hundred twenty hertz."

def test_khz_is_rendered_to_one_allowed_spoken_form():
    r = {"text": "Set the filter to 8 kHz.", "cutoff_hz": 8000, "intent": "SET_FILTER"}
    assert render_speech_surface(r) in {
        "Set the filter to eight kilohertz.",
        "Set the filter to eight K hertz.",
        "Set the filter to eight thousand hertz.",
    }

def test_agc_is_spelled_out():
    r = {"text": "Enable AGC.", "intent": "ENABLE_FEATURE"}
    assert render_speech_surface(r) == "Enable A G C."

def test_db_renders_to_valid_spoken_form():
    record = {
        "text": "Set channel two gain to minus six dB.",
        "intent": "SET_GAIN",
        "channel": 2,
        "gain_db": -6,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": None,
        "query_target": None,
        "reset_scope": None,
        "template_family": "set_gain_test",
    }

    result = render_speech_surface(record)

    assert result in {
        "Set channel two gain to minus six D B.",
        "Set channel two gain to minus six decibels.",
    }

def test_db_renders_to_valid_spoken_form():
    record = {
        "text": "Set channel two gain to minus six dB.",
        "intent": "SET_GAIN",
        "channel": 2,
        "gain_db": -6,
        "direction": None,
        "amount_db": None,
        "filter_type": None,
        "cutoff_hz": None,
        "feature": None,
        "threshold_db": None,
        "power_mode": None,
        "query_target": None,
        "reset_scope": None,
        "template_family": "set_gain_test",
    }

    result = render_speech_surface(record)

    assert result in {
        "Set channel two gain to minus six D B.",
        "Set channel two gain to minus six decibels.",
    }

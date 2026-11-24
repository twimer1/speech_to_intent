"""Basic validation checks for dataset_schema.py."""

from speech_to_intent.data.dataset_schema import (
    Direction,
    Feature,
    Intent,
    IntentRecord,
    ResetScope,
    validate_record,
)


def expect_valid(record: IntentRecord) -> None:
    validate_record(record)


def expect_invalid(record: IntentRecord) -> None:
    try:
        validate_record(record)
    except ValueError:
        return
    raise AssertionError(f"Expected invalid record: {record}")


def run_tests() -> None:
    expect_valid(
        IntentRecord(
            text="Set channel two gain to minus six dB.",
            intent=Intent.SET_GAIN,
            channel=2,
            gain_db=-6,
            template_family="set_gain_direct_01",
        )
    )

    expect_valid(
        IntentRecord(
            text="Turn channel two down by six dB.",
            intent=Intent.ADJUST_GAIN,
            channel=2,
            direction=Direction.DECREASE,
            amount_db=6,
            template_family="adjust_gain_direct_01",
        )
    )

    expect_valid(
        IntentRecord(
            text="Set the compressor threshold to minus eighteen dB.",
            intent=Intent.SET_THRESHOLD,
            feature=Feature.COMPRESSOR,
            threshold_db=-18,
            template_family="set_threshold_compressor_01",
        )
    )

    expect_valid(
        IntentRecord(
            text="Reset channel three.",
            intent=Intent.RESET_CONFIGURATION,
            reset_scope=ResetScope.CHANNEL,
            channel=3,
            template_family="reset_channel_01",
        )
    )

    expect_invalid(
        IntentRecord(
            text="Set channel seven gain to minus six dB.",
            intent=Intent.SET_GAIN,
            channel=7,
            gain_db=-6,
            template_family="invalid_channel_example",
        )
    )

    expect_invalid(
        IntentRecord(
            text="Set the noise reduction threshold to minus eighteen dB.",
            intent=Intent.SET_THRESHOLD,
            feature=Feature.NOISE_REDUCTION,
            threshold_db=-18,
            template_family="unsupported_threshold_example",
        )
    )

    expect_invalid(
        IntentRecord(
            text="Reset a channel.",
            intent=Intent.RESET_CONFIGURATION,
            reset_scope=ResetScope.CHANNEL,
            template_family="missing_channel_example",
        )
    )

    print("All dataset schema tests passed.")


if __name__ == "__main__":
    run_tests()

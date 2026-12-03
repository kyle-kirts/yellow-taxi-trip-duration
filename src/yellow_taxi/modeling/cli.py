from yellow_taxi.dataset import TEST_PATH, TRAIN_PATH

DEFAULT_TUNE_SAMPLE = 1.0
DEFAULT_WEATHER = "on"


def add_data_arguments(parser):
    parser.add_argument("--cleaned", default=TRAIN_PATH, help="Prepared training root with fold partitions")
    parser.add_argument("--sample", type=float, default=0.01, help="Fraction of each dataset to use (1 = all trips)")
    parser.add_argument("--test-path", default=TEST_PATH, help="Separate prepared test root")
    parser.add_argument("--test-year", type=int, help="Score one prepared test year (default: all available years)")


def validate_data_arguments(parser, args):
    if not 0 < args.sample <= 1:
        parser.error("--sample must be in (0, 1]")
    if args.test_year is not None and not 1 <= args.test_year <= 9999:
        parser.error("--test-year must be a valid year")

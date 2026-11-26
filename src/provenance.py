"""Provenance labels used for every field in the project."""

PUBLISHED_MEASURED = "PUBLISHED_MEASURED"      # values transcribed from Rodrigues & Brandao (2022)
QEMSCAN_REFERENCE = "QEMSCAN_REFERENCE"        # coal-based QEMSCAN workbook - structure reference only
SYNTHETIC_ASSUMPTION = "SYNTHETIC_ASSUMPTION"  # editable assumption, NOT a measurement
USER_SUPPLIED = "USER_SUPPLIED"                # value edited / uploaded by the user
MODEL_OUTPUT = "MODEL_OUTPUT"                  # calculated by the simulator

ALL_LABELS = [PUBLISHED_MEASURED, QEMSCAN_REFERENCE, SYNTHETIC_ASSUMPTION, USER_SUPPLIED, MODEL_OUTPUT]

DESCRIPTIONS = {
    PUBLISHED_MEASURED: "Measured values from the iron-ore research paper (AGEO 1-4, Alegria mine). "
                        "Reference/calibration data - NOT measurements of the two BHQ domains.",
    QEMSCAN_REFERENCE: "Coal-particulate QEMSCAN workbook. Used only to learn table layout and the "
                       "PSD / liberation / association workflow. Never used as iron-ore values.",
    SYNTHETIC_ASSUMPTION: "Illustrative assumption created because no site data were supplied. "
                          "Replace with real laboratory / plant data.",
    USER_SUPPLIED: "Value entered or uploaded by the user in the dashboard.",
    MODEL_OUTPUT: "Calculated by the prototype simulator (not plant-validated).",
}

COLORS = {
    PUBLISHED_MEASURED: "#1f77b4",
    QEMSCAN_REFERENCE: "#7f7f7f",
    SYNTHETIC_ASSUMPTION: "#ff7f0e",
    USER_SUPPLIED: "#9467bd",
    MODEL_OUTPUT: "#2ca02c",
}

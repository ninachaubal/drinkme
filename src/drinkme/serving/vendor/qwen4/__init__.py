"""Qwen4-35B-A3B's chat encoder, `encoding_qwen4.py`, vendored verbatim from
the model's Hub repository (Apache-2.0; LICENSE and NOTICE beside it).

It renders OpenAI-style messages into segments, each tagged with whether
control-token text in it may become a control token: scaffolding may, message
data never. drinkme drives it from serving/qwen4_chat.py; it is never edited
here, and nothing is imported from a model snapshot at runtime. The constants
below record where the bytes came from; tests/test_qwen4_chat.py fails if the
vendored file's sha256 differs from ENCODER_SHA256.
"""

UPSTREAM_REPO = "Qwen/Qwen4-35B-A3B"
UPSTREAM_COMMIT = "849378c8db0d4537b7c6731738147378729d8920"
ENCODER_FILE = "encoding_qwen4.py"
ENCODER_SHA256 = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"

# Readable format examples

`header-basic.json` and `header-configs.json` are diagnostic JSON projections of CBOR headers.
A value such as `{"hex": "…"}` denotes a CBOR byte string, not an on-disk JSON object.
Real `.cozytensors` headers use the binary CBOR encoding in [the specification](../cozytensors.md).

`tree-basic.json` and `model-basic.json` show the JSON document forms. Some chunk and asset
references are synthetic fixture identities; these examples are not a complete downloadable model.
The model's release `1.0` names the example tree's exact bytes as its `int8` lane.

[Schema files](../schema/) describe structure; the specification also defines canonical encoding,
duplicate-key refusal, bounds, reference closure, construction order and decoding requirements.

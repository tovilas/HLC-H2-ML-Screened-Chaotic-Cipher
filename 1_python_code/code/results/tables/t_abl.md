| Variant | Exact | Strict NPCR | Strict UACI | Repeat same | Linear % | Stage-specific test |
|------------------------|-------:|--------:|--------:|--------:|--------:|---------------------------------|
| HLC-H2 (all stages) | 12/12 | 56/60 | 57/60 | 0/12 | 0.39 | all stage tests passed |
| SHA-256 instead of scrypt | 12/12 | 58/60 | 59/60 | 0/12 | 0.39 | 0.47 µs per guess (scrypt 77 ms) |
| Key split into parts (no KDF) | 12/12 | 59/60 | 58/60 | 0/12 | 0.39 | 96/384 key-bit changes leave the image unchanged (full: 0/384) |
| No learned screen | 12/12 | 57/60 | 57/60 | 0/12 | 0.39 | 19/1000 weak keys (with screen: 0) |
| No exact orbit check | 12/12 | 55/60 | 57/60 | 0/12 | 0.39 | 31/1000 weak keys |
| Neither screen nor check | 12/12 | 58/60 | 57/60 | 0/12 | 0.39 | 431/1000 weak keys |
| Floating point instead of fixed point | 12/12 | 57/60 | 59/60 | 0/12 | 0.39 | second implementation decrypts 0/12 images (fixed point: 12/12 equal) |
| Zero keystream | 12/12 | 57/60 | 53/60 | 12/12 | 0.39 | same image gives the same cipher image |
| Fixed nonce | 12/12 | 56/60 | 57/60 | 12/12 | 0.40 | same image gives the same cipher image |
| AES-256-CTR keystream (control) | 12/12 | 57/60 | 57/60 | 0/12 | 0.39 | none (control) |
| Identity S-box | 12/12 | 0/60 | 17/60 | 0/12 | 100.00 | cipher is linear mod 256 |
| No permutation | 12/12 | 0/60 | 0/60 | 0/12 | 99.94 | change stays in one row and channel |
| XOR chaining | 12/12 | 0/60 | 0/60 | 0/12 | 65.29 | differences cancel |
| Single-tap chaining | 12/12 | 55/60 | 57/60 | 0/12 | 0.39 | meeting bytes unchanged 1.39× too often |
| Forward pass only | 12/12 | 0/60 | 0/60 | 0/12 | 7.68 | bytes before the change unaffected |
| One round | 12/12 | 0/60 | 0/60 | 0/12 | 99.94 | change stays in one lane |
| Two rounds | 12/12 | 0/60 | 0/60 | 0/12 | 71.85 | change reaches 28.05 % of bytes |
| No authentication tag | 12/12 | 56/60 | 57/60 | 0/12 | 0.39 | modified images accepted: 12/12 |

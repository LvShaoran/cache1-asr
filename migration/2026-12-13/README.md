# Research materials migration archive

This branch contains a compressed transfer bundle for the research materials and conversation records discussed in the migration checklist. The archive contains 1,902 source files (725,643,520 bytes at packaging time), plus an in-archive README and manifest. The latest conversation log was included at packaging time.

The repository is public. Three upload copies had 35 high-confidence credential values replaced; local originals were not modified. A scan of 1,712 text files in the prepared bundle found no remaining high-confidence provider tokens, bearer tokens, or private key blocks.

## Restore

Download all `cache1-asr-migration.tar.zst.part-*` files into one directory, then run:

```sh
cat cache1-asr-migration.tar.zst.part-* > cache1-asr-migration.tar.zst
sha256sum -c SHA256SUMS.txt
zstd -t cache1-asr-migration.tar.zst
tar --zstd -xf cache1-asr-migration.tar.zst
```

The in-archive `MANIFEST.json` lists each included relative path, category, size, and SHA-256 digest.

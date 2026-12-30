# Releasing

1. Move the notes in `CHANGELOG.md` under a heading for the new version, and set `VERSION` in `app/args.blood` and `serve/args.blood`, and the version in the download links in `README.md`. Merge that.
2. Tag the merge commit `v` plus the version and push the tag. The release workflow waits for `ci-pass`, builds, checks, and drafts the release.
3. On a real Mac and on a Linux machine with a GPU, build the same commit and run `tools/check_release.sh v0.1.0 path/to/weights.bin`. It downloads the draft, checks the checksums, and makes both programs speak. CI cannot do this: its Macs are virtual and have no Metal 4, and its Linux machines have no GPU.
4. Publish the draft.

New weights get their own release, `weights-2` and so on. Change the name in `README.md` and `tools/release_notes.sh`, and the checksum in `tools/weights.sha256`.

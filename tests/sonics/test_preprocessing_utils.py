import math

import pandas as pd

from music_detection.sonics.preprocessing.download_youtube import section_for
from music_detection.sonics.preprocessing.prepare_clips import (
    apply_genre_tags,
    assign_splits,
    balance_groups,
    clip_region,
    parse_volumedetect,
    clip_starts,
    song_groups,
)
from music_detection.sonics.preprocessing.tag_genres import AUDIOSET_GENRES, summarise_genres
from music_detection.sonics.preprocessing.utils import COARSE_GENRES, allocate, coarse_genre, normalise_split


def test_normalise_split_maps_sonics_names():
    assert normalise_split(" Valid ") == "val"
    assert normalise_split("train") == "train"


def test_allocate_is_proportional_and_exact():
    assert allocate(10, {"a": 50, "b": 30, "c": 20}) == {"a": 5, "b": 3, "c": 2}
    assert sum(allocate(7, {"a": 1, "b": 100}).values()) == 7
    capped = allocate(10, {"a": 50, "b": 50}, caps={"a": 2, "b": 50})
    assert capped["a"] == 2 and sum(capped.values()) == 10


def test_clip_starts_never_overlap_and_skip_short_songs():
    def no_overlap(starts):
        return all(b - a >= 10.0 - 1e-6 for a, b in zip(starts, starts[1:]))

    long_song = clip_starts(180.0, 2.0, (45.0, 85.0), 3, 10.0, 0.1, 0.9)       # buffered, from the region
    assert long_song == [49.0, 60.0, 71.0] and no_overlap(long_song)
    human_section = clip_starts(40.0, 0.0, (0.0, 40.0), 3, 10.0, 0.1, 0.9)
    assert human_section == [4.0, 15.0, 26.0]
    udio_32 = clip_starts(32.0, 1.0, (0.0, 32.0), 3, 10.0, 0.1, 0.9)            # back-to-back, after skip
    assert udio_32 == [1.5, 11.5, 21.5] and no_overlap(udio_32) and udio_32[-1] + 10.0 <= 32.0
    tight = clip_starts(30.5, 3.0, (0.0, 30.5), 3, 10.0, 0.1, 0.9)              # skip ignored when it won't fit
    assert tight == [0.25, 10.25, 20.25]
    assert clip_starts(25.0, 0.0, (0.0, 25.0), 3, 10.0, 0.1, 0.9) == []         # too short: skipped


def test_section_for_clamps_to_the_song():
    assert section_for(176, 40, 0.25) == (44.0, 84.0)
    assert section_for(30, 40, 0.25) == (0.0, 30.0)


def test_coarse_genre_maps_prompt_styles_and_lyrics_site_tags():
    cases = {
        "Hip Hop": "hiphop", "trap": "hiphop", "rb": "rnb_soul", "R&B": "rnb_soul",
        "heavy metal": "metal", "indie rock": "rock", "synthwave": "electronic", "k-pop": "pop",
        "country": "country_folk", "classical": "classical", "misc": "other",
        "Rhythm and blues": "rnb_soul",
    }
    for raw, expected in cases.items():
        assert coarse_genre(raw) == expected, raw
    assert coarse_genre(float("nan")) == "unknown"
    assert coarse_genre("") == "unknown"


def test_clip_region_matches_human_sections():
    assert clip_region(180.0, 2.0, False, 0.25, 40.0) == (45.0, 85.0)  # AI song: 40 s from 25%
    assert clip_region(32.0, 1.0, False, 0.25, 40.0) == (0.0, 32.0)    # short AI song: whole song
    assert clip_region(40.0, 0.0, True, 0.25, 40.0) == (0.0, 40.0)     # downloaded human section


def test_parse_volumedetect():
    text = "[Parsed_volumedetect_0 @ 0x1] mean_volume: -18.3 dB\n[Parsed_volumedetect_0 @ 0x1] max_volume: -0.5 dB\n"
    assert parse_volumedetect(text) == (-18.3, -0.5)
    mean, peak = parse_volumedetect("mean_volume: -inf dB\nmax_volume: -inf dB")
    assert math.isinf(mean) and math.isinf(peak)
    assert parse_volumedetect("nothing here") == (None, None)


def test_balance_groups_equalises_every_split_and_genre():
    reals = pd.DataFrame({"split": ["train"] * 4, "genre": ["pop", "pop", "pop", "rock"],
                          "generator": "human", "sonics_label": "real"})
    fakes = pd.DataFrame({"split": ["train"] * 6, "genre": ["pop", "pop", "rock", "rock", "rock", "rock"],
                          "generator": ["a", "b", "a", "a", "b", "b"], "sonics_label": "full fake"})
    kept_real, kept_fake = balance_groups(reals, fakes, ["split", "genre"], seed=0)
    assert kept_real["genre"].value_counts().to_dict() == {"pop": 2, "rock": 1}
    assert kept_fake["genre"].value_counts().to_dict() == {"pop": 2, "rock": 1}


def test_audioset_buckets_use_the_same_names_as_metadata_buckets():
    assert set(AUDIOSET_GENRES.values()) <= {name for name, _ in COARSE_GENRES} | {"other"}


def test_summarise_genres_picks_the_strongest_bucket():
    result = summarise_genres({"Hip hop music": 0.6, "Pop music": 0.3, "Rock music": 0.1, "Funk": 0.2})
    assert result["genre"] == "hiphop" and result["top_label"] == "Hip hop music"
    assert result["second_genre"] == "pop"
    assert summarise_genres({"Pop music": 0.01, "Jazz": 0.02})["genre"] == "uncertain"


def test_apply_genre_tags_overrides_metadata(tmp_path):
    tags = tmp_path / "genre_tags.csv"
    pd.DataFrame({"key": ["real_abc", "fake_x"], "genre": ["rock", "pop"], "top_label": ["Rock music", "Pop music"]}).to_csv(tags, index=False)
    frame = pd.DataFrame({"key": ["real_abc", "real_zzz"], "genre": ["unknown", "unknown"], "genre_raw": ["", ""]})
    assert apply_genre_tags(frame, tags, frame["key"])
    assert list(frame["genre"]) == ["rock", "unknown"]
    assert not apply_genre_tags(frame, tmp_path / "missing.csv", frame["key"])


def test_song_groups_keep_prompts_and_artists_together():
    frame = pd.DataFrame({
        "label_int": [1, 1, 0, 0],
        "key": ["fake_fake_7_suno_0", "fake_fake_7_suno_1", "real_a", "real_b"],
        "stem": ["fake_7_suno_0", "fake_7_suno_1", None, None],
        "artist": [None, None, "Adele", "adele "],
    })
    groups = song_groups(frame)
    assert groups[0] == groups[1] == "prompt:7"
    assert groups[2] == groups[3] == "artist:adele"


def test_assign_splits_is_proportional_per_stratum_and_keeps_groups_together():
    rows = []
    for genre in ("pop", "rock"):
        for i in range(100):
            rows.append({"label_int": 1, "genre": genre, "generator": "suno", "group": f"{genre}{i // 2}"})
    songs = pd.DataFrame(rows)
    split = assign_splits(songs, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=0)
    for genre in ("pop", "rock"):
        counts = split[songs["genre"] == genre].value_counts().to_dict()
        assert counts == {"train": 80, "val": 10, "test": 10}, counts
    assert (songs.assign(split=split).groupby("group")["split"].nunique() == 1).all()


def test_relocate_manifest_rewrites_mac_paths_and_relative_paths(tmp_path):
    from music_detection.sonics.preprocessing.relocate_manifest import relocate

    paths = pd.Series(["/Users/x/Datasets/SONICS/clips/real/a.flac", "fake/b.flac"])
    out = relocate(paths, tmp_path / "clips")
    prefix = (tmp_path / "clips").resolve().as_posix()
    assert list(out) == [f"{prefix}/real/a.flac", f"{prefix}/fake/b.flac"]

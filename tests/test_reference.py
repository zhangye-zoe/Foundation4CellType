import pandas as pd
import pytest

from foundation4cell.reference import (
    SECTION_TO_SLIDE, _read_annotation_files, assign_hierarchical_labels,
    create_splits, map_label, normalize_cell_id, normalize_label, parse_section,
)


def test_mapping_preserves_inference_and_exclusions():
    inferred = map_label("Tumor Cells")
    assert inferred["target_type"] == "Epithelial"
    assert inferred["mapping_level"] == "broad_inferred"
    assert "not marker-confirmed" in inferred["mapping_note"]

    mixed = map_label("Epithelial and myoepithelial cells")
    assert mixed["target_type"] is None
    assert mixed["mapping_level"] == "ambiguous_mixed"


def test_cell_id_and_section_normalization():
    assert normalize_cell_id(b"abc-1") == "abc-1"
    assert normalize_cell_id("b'abc-1'") == "abc-1"
    assert normalize_label("CXCL14+ CAFs") == "cxcl14 positive cafs"
    assert parse_section("TENX191_S1_Top_cell_groups.csv") == "S1-Top"


def test_parent_labels_are_not_parallel_to_observed_children():
    source = pd.DataFrame({
        "target_type": ["Epithelial", "Basal-myoepithelial", "Immune", "T cell", "Macrophage"],
        "mapping_level": ["broad", "subtype", "broad", "subtype", "subtype"],
        "cell_state": [""] * 5,
        "mapping_note": [""] * 5,
    })
    mapped = assign_hierarchical_labels(source)
    assert mapped.loc[0, "fine_label"] == "Epithelial__unresolved"
    assert mapped.loc[2, "fine_label"] == "Immune__unresolved"
    assert mapped.loc[3, "fine_label"] == "T cell"
    assert mapped.loc[0, "coarse_label"] == "Epithelial"
    assert mapped.loc[3, "coarse_label"] == "Immune"


def test_spatial_split_is_within_each_slide_and_reproducible():
    rows = []
    for slide in ["TENX191", "TENX192"]:
        for label in ["A", "B", "C"]:
            for i in range(50):
                rows.append({
                    "slide_id": slide, "cell_id": f"{slide}_{label}_{i}",
                    "fine_label": label, "x": float(i), "y": float(i),
                })
    df = pd.DataFrame(rows)
    first = create_splits(df, seed=7)
    second = create_splits(df, seed=7)
    assert first["split"].tolist() == second["split"].tolist()
    counts = first.groupby(["slide_id", "split"]).size().unstack()
    assert (counts["test"] == 30).all()
    assert (counts["train"] == 96).all()
    assert (counts["val"] == 24).all()
    # The test stripe is the largest-y region in each section.
    for _, group in first.groupby("slide_id"):
        assert group.loc[group.split.eq("test"), "y"].min() >= group.loc[group.split.ne("test"), "y"].max()



def test_reads_all_twelve_sections_and_requires_real_cell_ids(tmp_path):
    section_names = {
        "S1-Top": "S1_Top", "S1-Middle": "S1_Middle", "S1-Bottom": "S1_Bottom",
        "S2-Top": "S2_Top", "S2-Middle": "S2_Middle", "S2-Bottom": "S2_Bottom",
        "S3-Top": "S3_Top", "S3-Middle": "S3_Middle", "S3-Bottom": "S3_Bottom",
        "S4-Top": "S4_Top", "S4-Middle": "S4_Middle", "S4-Bottom": "S4_Bottom",
    }
    for section, slide_id in SECTION_TO_SLIDE.items():
        pd.DataFrame({"cell_id": [f"{slide_id}_cell_1"], "group": ["0_Tumor Cells"]}).to_csv(
            tmp_path / f"{slide_id}_{section_names[section]}_cell_groups.csv", index=False
        )
    cells, audit, conflicts = _read_annotation_files(tmp_path, expected_files=12)
    assert len(cells) == 12
    assert set(cells.slide_id) == set(SECTION_TO_SLIDE.values())
    assert audit.n_unique_cells.sum() == 12
    assert conflicts.empty

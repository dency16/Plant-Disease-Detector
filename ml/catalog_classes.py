"""
Script to extract and catalog all unique plant disease classes from
Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified and export the exact
class-to-index mapping into ml/class_names.json.
"""

from datasets import load_dataset

from ml.preprocess import DEFAULT_CLASS_NAMES_PATH, export_class_mapping


def catalog_classes():
    print("Connecting to Hugging Face dataset metadata...")
    dataset = load_dataset(
        "Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified",
        split="train",
        streaming=True,
    )

    class_feature = dataset.features.get("class")

    if hasattr(class_feature, "names") and class_feature.names:
        classes = class_feature.names
    else:
        print("Extracting unique class labels by sampling...")
        found_classes = set()
        for i, example in enumerate(dataset):
            lbl = example.get("class")
            if lbl:
                found_classes.add(lbl)
            if i >= 1000 or len(found_classes) >= 38:
                break
        classes = sorted(found_classes)

    class_to_index = export_class_mapping(classes, output_path=DEFAULT_CLASS_NAMES_PATH)

    print(
        f"\nSuccessfully exported {len(class_to_index)} classes "
        f"into {DEFAULT_CLASS_NAMES_PATH}!"
    )
    print("\nPreview of class-to-index mapping:")
    for class_name, idx in list(class_to_index.items())[:10]:
        print(f"  {idx}: {class_name}")
    if len(class_to_index) > 10:
        print(f"  ... and {len(class_to_index) - 10} more.")


if __name__ == "__main__":
    catalog_classes()

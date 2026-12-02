from tests.expansion_helpers import dataset, paired_dataset


def _paired(context, *, same: bool = False):
    records = [
        {"id": "a", "input": "x", "positive": "abc", "negative": "abc" if same else "abd"},
        {"id": "b", "input": "x", "positive": "efg", "negative": "efg" if same else "efh"},
    ]
    spans = {
        record["id"]: {
            "positive": {"positive_response": (1, 3)},
            "negative": {"negative_response": (1, 3)},
        }
        for record in records
    }
    return paired_dataset(context, records, members=("positive", "negative"), spans=spans)


def _class_data(context):
    records = [
        {"id": "a", "input": "abc", "class": "positive", "truth": "P"},
        {"id": "b", "input": "abd", "class": "positive", "truth": "P"},
        {"id": "c", "input": "xyz", "class": "negative", "truth": "N"},
        {"id": "d", "input": "xyw", "class": "negative", "truth": "N"},
    ]
    spans = {record["id"]: {"response": (1, 3)} for record in records}
    return dataset(context, records, spans=spans)

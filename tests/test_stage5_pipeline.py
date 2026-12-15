from pathlib import Path

import joblib


def test_stage5_pipeline_loads_and_predicts():
    pipeline_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "symptom_pipeline_stage5.pkl"
    )
    pipeline = joblib.load(pipeline_path)

    prediction = pipeline.predict(
        ["I have a headache and fever."]
    )

    assert len(prediction) == 1
    assert isinstance(prediction[0], str)
    assert prediction[0] in pipeline.classes_


def test_stage5_pipeline_has_expected_components():
    pipeline_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "symptom_pipeline_stage5.pkl"
    )
    pipeline = joblib.load(pipeline_path)

    assert "tfidf" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps

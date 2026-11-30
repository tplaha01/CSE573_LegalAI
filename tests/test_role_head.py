import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from models.inlegalbert_role_classifier import InLegalBertRoleClassifier, save_classifier


class RoleHeadArtifactTest(unittest.TestCase):
    def test_scaled_and_passthrough_heads_roundtrip(self):
        features = np.random.default_rng(42).normal(size=(10, 798))
        labels = ['FACTS', 'REASONING'] * 5
        sentences = [
            {'sentence_id': 'later', 'page': 2, 'text': 'The court considered the evidence.'},
            {'sentence_id': 'earlier', 'page': 1, 'text': 'Counsel for the appellant submitted that the claim was barred.'},
        ]
        for scale in (StandardScaler(), 'passthrough'):
            with self.subTest(scale=str(scale)), tempfile.TemporaryDirectory() as directory:
                classifier = Pipeline([('scale', scale), ('clf', LinearSVC(dual='auto'))]).fit(features, labels)
                path = Path(directory) / 'classifier.joblib'
                save_classifier(classifier, ['sample'], path)
                model = InLegalBertRoleClassifier(path)
                self.assertTrue(model.use_cues)
                self.assertEqual(model.predict_document([]), [])
                with patch('models.inlegalbert_role_classifier.encode_contexts', return_value=np.zeros((2, 768))):
                    result = model.predict_document(sentences)
                self.assertEqual([r['sentence_id'] for r in result], ['later', 'earlier'])
                self.assertEqual(result[1]['rhetorical_role_prediction'], 'ARGUMENTS')

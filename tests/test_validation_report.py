"""Validation report must verify exactly validation rows, without test predictions."""
import unittest
from mfwd.classification.metrics import summarize_by_period
from scripts.report_classification import verify_predictions


class ValidationReportTests(unittest.TestCase):
    def test_validation_coverage_and_scores(self):
        classes=['A','B']
        rows=[dict(sample_id='a',split='val',tray_id='1',track_id='1',period='Early',species='A',class_id='0'),
              dict(sample_id='b',split='val',tray_id='2',track_id='2',period='Late',species='B',class_id='1'),
              dict(sample_id='heldout',split='test',tray_id='3',track_id='3',period='Late',species='B',class_id='1')]
        predictions=[]
        for row in rows[:2]:
            p=dict(row);truth=int(row['class_id']);probs=[.2,.2];probs[truth]=.8
            p.update(true_class=truth,pred_class=truth,probabilities=probs,probability=.8);predictions.append(p)
        scores=summarize_by_period(predictions,2)
        result=dict(classes=classes,val=scores['All'],val_by_period=scores)
        calculated,matched=verify_predictions(result,predictions,rows,split='val')
        self.assertEqual(calculated['All']['accuracy'],1.)
        self.assertEqual(set(matched),{'a','b'})
        with self.assertRaises(ValueError):verify_predictions(result,predictions[:1],rows,split='val')
        with self.assertRaises(ValueError):verify_predictions(result,predictions+[predictions[0]],rows,split='val')
        result['val']=dict(scores['All'],accuracy=.5)
        with self.assertRaises(ValueError):verify_predictions(result,predictions,rows,split='val')


if __name__=='__main__':unittest.main()

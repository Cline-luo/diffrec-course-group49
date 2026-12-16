import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, MagicMock
import tempfile
import json
import importlib.util
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from helpers.CourseRunner import CourseRunner, ranking_metrics, stable_topk
from models.general.DiffRec import DiffRec
from models.general.diffrec_core.diffusion import Diffusion
from models.general.BPRMF import BPRMF
from models.general.LightGCN import LightGCN


def fixture():
    frames = {p:pd.DataFrame(rows, columns=['user_id','item_id','time']) for p,rows in {
        'train':[(1,1,1),(1,2,2),(2,2,1)],
        'dev':[(1,3,3),(2,4,2)], 'test':[(1,4,4),(2,3,3)]}.items()}
    corpus = SimpleNamespace(data_df=frames, n_users=3, n_items=5,
                             train_clicked_set={1:{1,2},2:{2}})
    parser = DiffRec.parse_model_args(argparse.ArgumentParser())
    args = parser.parse_args(['--dims','[8]','--steps','2'])
    args.device = torch.device('cpu')
    return args, corpus, DiffRec(args, corpus)


class CorrectnessTests(unittest.TestCase):
    def test_epsilon_target_matches_author_loss_and_inference(self):
        source = Path(__file__).resolve().parents[1]/'references/DiffRec/gaussian_diffusion.py'
        spec = importlib.util.spec_from_file_location('author_eps',source)
        author = importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
        _,_,model = fixture();model.eval()
        ours = Diffusion(5,.01,.0005,.005,'eps')
        original = author.GaussianDiffusion(author.ModelMeanType.EPSILON,'linear-var',.01,.0005,.005,5,torch.device('cpu'))
        x = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,0.]])
        ts = torch.tensor([0,3])
        original.sample_timesteps = lambda *a:(ts,torch.ones(2))
        torch.manual_seed(42)
        expected = original.training_losses(model.network,x,True)['loss'].mean()
        torch.manual_seed(42)
        with patch('torch.multinomial',return_value=ts):
            actual = ours.training_loss(model.network,x)
        torch.testing.assert_close(actual,expected)
        for forward_steps in [0,2]:
            torch.manual_seed(42);expected = original.p_sample(model.network,x,forward_steps)
            torch.manual_seed(42);actual = ours.predict(model.network,x,forward_steps)
            torch.testing.assert_close(actual,expected)

    def test_epsilon_conversion_and_invalid_zero_noise(self):
        d = Diffusion(5,.01,mean_type='eps')
        x,eps,t = torch.randn(3,4),torch.randn(3,4),torch.tensor([0,2,4])
        torch.testing.assert_close(d.x0_from_eps(d.q_sample(x,t,eps),t,eps),x,atol=2e-6,rtol=2e-6)
        with self.assertRaises(ValueError):
            Diffusion(5,0,mean_type='eps')
        self.assertNotIn('eps_weight',d.state_dict())  # historical x0 checkpoints remain loadable

    def test_sampling_and_loss_weighting_are_independent(self):
        diffusion = Diffusion(2,.01)
        diffusion.history[0] = 1
        diffusion.history[1] = 3
        diffusion.counts[:] = 10
        expected = torch.tensor([.999*.25+.001/2,.999*.75+.001/2],dtype=torch.float64)
        torch.testing.assert_close(diffusion.timestep_probabilities('importance'),expected)
        torch.testing.assert_close(diffusion.timestep_probabilities('uniform'),torch.tensor([.5,.5]))
        x = torch.ones(2,4)
        network = lambda x,t: torch.zeros_like(x)
        with patch('torch.multinomial',return_value=torch.tensor([0,1])):
            unweighted = diffusion.training_loss(network,x,'uniform',False)
            weighted = diffusion.training_loss(network,x,'uniform',True)
        torch.testing.assert_close(unweighted,torch.tensor(1.))
        torch.testing.assert_close(weighted,diffusion.weight.mean())

    def test_importance_correction_preserves_uniform_objective(self):
        probabilities = torch.tensor([.1,.3,.6],dtype=torch.float64)
        losses = torch.tensor([2.,5.,9.],dtype=torch.float64)
        torch.testing.assert_close((probabilities*losses/(3*probabilities)).sum(),losses.mean())

    def test_checkpoint_selection_can_use_recall_instead_of_ndcg(self):
        with tempfile.TemporaryDirectory() as directory:
            runner,model,data = self.training_runner(directory,eval_every=1)
            runner.main_metric,runner.main_topk,runner.epoch = 'Recall@20',20,2
            runner.evaluate = MagicMock(side_effect=[{'Recall@20':.2,'NDCG@20':.9},
                                                     {'Recall@20':.3,'NDCG@20':.8}])
            runner.train(data)
            self.assertEqual(runner.best_epoch,2)
            self.assertEqual(model.save_model.call_count,2)

    def training_runner(self, directory, eval_every=2, budget=0):
        args = SimpleNamespace(train=1,epoch=100,check_epoch=1,test_epoch=-1,early_stop=4,
            lr=.001,batch_size=2,eval_batch_size=2,l2=0,optimizer='Adam',num_workers=0,
            pin_memory=0,topk='1',metric='Recall,NDCG',main_metric='NDCG@1',
            log_file=str(Path(directory)/'train.log'),eval_every=eval_every,max_seconds=budget)
        runner = CourseRunner(args)
        runner.fit = MagicMock(return_value=.1)
        runner.evaluate = MagicMock(return_value={'NDCG@1':.5})
        model = MagicMock()
        return runner, model, {'train':SimpleNamespace(model=model),'dev':object()}

    def test_early_stop_counts_validation_events_and_keeps_first_tie(self):
        with tempfile.TemporaryDirectory() as directory:
            runner,model,data = self.training_runner(directory)
            runner.train(data)
            self.assertEqual(len(runner.training_history),10)
            self.assertEqual(runner.best_epoch,2)
            self.assertEqual(runner.stop_reason,'early_stopping')
            self.assertEqual(runner.evaluate.call_count,5)
            model.save_model.assert_called_once()
            self.assertEqual(len(json.loads((Path(directory)/'history.json').read_text())),10)

    def test_time_budget_saves_even_between_scheduled_validations(self):
        with tempfile.TemporaryDirectory() as directory:
            runner,model,data = self.training_runner(directory,eval_every=5,budget=.5)
            with patch('helpers.CourseRunner.time.perf_counter', side_effect=[0,0,1,1]):
                runner.train(data)
            self.assertEqual(runner.best_epoch,1)
            self.assertEqual(runner.stop_reason,'time_budget')
            self.assertEqual(len(runner.training_history),1)
            model.save_model.assert_called_once()
            model.load_model.assert_called_once()

    def test_fast_ranking_preserves_ties_and_masks(self):
        rng = np.random.default_rng(0)
        scores = rng.integers(0,5,(20,100)).astype(float)
        scores[:, :3] = -np.inf
        scores[0,:] = -np.inf
        scores[0,50] = 1
        expected = np.argsort(-scores,axis=1,kind='stable')[:,:20]
        expected[~np.isfinite(np.take_along_axis(scores,expected,axis=1))] = -1
        np.testing.assert_equal(stable_topk(scores,20),expected)
    def test_baseline_fast_scores_match_original_forward(self):
        _, corpus, _ = fixture()
        users, items = torch.tensor([1,2]), torch.tensor([1,2,3,4])
        for cls in [BPRMF, LightGCN]:
            parser = cls.parse_model_args(argparse.ArgumentParser())
            args = parser.parse_args(['--emb_size','8'])
            args.device = torch.device('cpu')
            model = cls(args,corpus).eval()
            if cls is BPRMF:
                expected = model.u_embeddings(users) @ model.i_embeddings(items).T
            else:
                u,i = model.encoder(users,items)
                expected = u @ i.T
            actual = model({'user_id':users,'item_id':items.repeat(2,1),'batch_size':2})['prediction']
            torch.testing.assert_close(actual,expected)

    def test_multi_positive_metric(self):
        got = ranking_metrics([[1,4,2]], [{1,2}], [2,3])
        self.assertEqual(got['Recall@2'], .5)
        self.assertEqual(got['Recall@3'], 1)
        self.assertAlmostEqual(got['NDCG@3'], 1.5/(1+1/np.log2(3)))

    def test_user_sampling_and_no_label_leakage(self):
        _, corpus, model = fixture()
        dataset = model.Dataset(model, corpus, 'train')
        self.assertEqual(len(dataset), 2)  # not three interaction rows
        np.testing.assert_equal(model.history_for(torch.tensor([1])).numpy(), [[1,1,0,0]])
        self.assertEqual(model.train_history[1,2], 0)  # validation target absent
        self.assertEqual(model.train_history[1,3], 0)  # test target absent

    def test_zero_noise_and_importance_branch(self):
        _, _, model = fixture()
        x = torch.tensor([[1.,0.,1.,0.]])
        for scale in [0,.01]:
            torch.manual_seed(0)
            diffusion = Diffusion(2, scale)
            for _ in range(64):
                loss = diffusion.training_loss(model.network, x)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                model.zero_grad()
            self.assertTrue((diffusion.counts == 10).all())
            model.eval()
            self.assertTrue(torch.isfinite(diffusion.predict(model.network, x)).all())

    def test_matches_author_loss_and_inference(self):
        source = Path(__file__).resolve().parents[1]/'references/DiffRec/gaussian_diffusion.py'
        if not source.exists():
            self.skipTest('Original reference file is not present')
        spec = importlib.util.spec_from_file_location('author_diffusion', source)
        author = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(author)
        _, _, model = fixture()
        model.eval()
        ours = Diffusion(5,.01,.0005,.005)
        original = author.GaussianDiffusion(author.ModelMeanType.START_X,
            'linear-var',.01,.0005,.005,5,torch.device('cpu'))
        x = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,0.]])
        timesteps = torch.tensor([0,3])
        original.sample_timesteps = lambda *a: (timesteps, torch.ones(2))
        torch.manual_seed(42)
        expected = original.training_losses(model.network,x,True)['loss'].mean()
        torch.manual_seed(42)
        with patch('torch.multinomial', return_value=timesteps):
            actual = ours.training_loss(model.network,x)
        torch.testing.assert_close(actual, expected)
        for forward_steps in [0,2]:
            torch.manual_seed(42)
            expected = original.p_sample(model.network,x,forward_steps)
            torch.manual_seed(42)
            actual = ours.predict(model.network,x,forward_steps)
            torch.testing.assert_close(actual,expected)

    def test_checkpoint_and_forward_equations(self):
        _, _, model = fixture()
        d = model.diffusion
        x, eps, t = torch.ones(2,4), torch.zeros(2,4), torch.tensor([0,1])
        expected = d.alpha[t].sqrt().float().unsqueeze(1)*x
        torch.testing.assert_close(d.q_sample(x,t,eps), expected)
        self.assertIn('diffusion.history', model.state_dict())
        model.eval()
        feed = {'user_id':torch.tensor([1]),'item_id':torch.tensor([[3,4]])}
        first = model(feed)['prediction']
        _, _, restored = fixture()
        restored.load_state_dict(model.state_dict())
        restored.eval()
        torch.testing.assert_close(first, restored(feed)['prediction'])

    def test_mask_does_not_consult_future_test_labels(self):
        _, corpus, model = fixture()
        args = SimpleNamespace(train=1, epoch=1, check_epoch=1, test_epoch=-1,early_stop=1,
            lr=.001,batch_size=2,eval_batch_size=2,l2=0,optimizer='Adam',num_workers=0,
            pin_memory=0,topk='1',metric='Recall,NDCG',main_metric='NDCG@1',log_file='test.log')
        runner = CourseRunner(args)
        data = SimpleNamespace(model=model, corpus=corpus, phase='dev')
        before = runner.evaluate(data,[1],[])
        corpus.data_df['test'] = pd.DataFrame([(1,3,5)],columns=['user_id','item_id','time'])
        self.assertEqual(before, runner.evaluate(data,[1],[]))


if __name__ == '__main__':
    unittest.main()
